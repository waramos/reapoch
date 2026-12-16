"""`tt run --detach`: a supervised run in a background process, against a temporary store."""

import json
import os
import sys
import textwrap
import time
from pathlib import Path

import pytest

from training_tracker._util import kill_process_tree, pid_alive
from training_tracker.launcher import cli, detach
from training_tracker.store import find_run, list_runs

posix_only = pytest.mark.skipif(sys.platform == "win32", reason="needs POSIX sessions and /proc")

STEPPING = """
import sys, time
import training_tracker as tt
run = tt.init(project="detach-test")
print("hello from the detached run", flush=True)
for step in range({steps}):
    run.log({{"loss": 1.0 / (step + 1)}}, step=step)
    if run.should_stop():
        break
    time.sleep(0.05)
run.finish()
"""


def _script(tmp_path: Path, steps: int) -> list[str]:
    path = tmp_path / "train.py"
    path.write_text(textwrap.dedent(STEPPING.format(steps=steps)), encoding="utf-8")
    return [sys.executable, str(path)]


def _until(check, what: str, timeout: float = 90.0):
    """Poll with a deadline, so a slow machine only makes a test slower."""
    deadline = time.monotonic() + timeout
    while True:
        value = check()
        if value:
            return value
        assert time.monotonic() < deadline, f"timed out waiting for {what}"
        time.sleep(0.05)


def _detach(capsys, tmp_path, steps, *options):
    capsys.readouterr()
    code = cli.main(["run", "--detach", *options, "--", *_script(tmp_path, steps)])
    out = capsys.readouterr()
    assert code == 0, out.err
    return out


def _run_id(out) -> str:
    return out.out.split()[1]


def _cleanup(run_id: str) -> None:
    """Whatever a test did, leave no supervisor or training process behind."""
    try:
        reader = find_run(run_id)
    except LookupError:
        return
    try:
        cli.main(["stop", run_id])
        deadline = time.monotonic() + 60
        while reader.state() not in ("finished", "failed", "stopped", "stale"):
            if time.monotonic() > deadline:
                break
            time.sleep(0.05)
    finally:
        status = reader.status()
        for pid in (status.get("supervisor_pid"), status.get("pid")):
            if pid and pid_alive(pid):
                try:
                    os.kill(pid, 9) if sys.platform != "win32" else None
                except OSError:
                    pass


def test_returns_while_the_run_goes_on_then_finishes(store, tmp_path, capsys):
    started = time.monotonic()
    out = _detach(capsys, tmp_path, 60)  # about three seconds of work
    run_id = _run_id(out)
    try:
        assert time.monotonic() - started < 30
        assert find_run(run_id).state() in ("created", "running")
        for follow_up in (f"tt logs {run_id} --follow", f"tt wait {run_id}", f"tt stop {run_id}"):
            assert follow_up in out.out
        assert cli.main(["show", run_id]) == 0
        _until(lambda: find_run(run_id).state() == "finished", "the run to finish")
        reader = find_run(run_id)
        assert "hello from the detached run" in reader.paths.stdout.read_text(encoding="utf-8")
        # The script says it finished; the supervisor records the exit code a moment later.
        _until(lambda: "exit_code" in reader.status(), "the exit code")
        assert reader.status()["exit_code"] == 0
        assert (reader.paths.root / detach.SUPERVISOR_LOG).is_file()
    finally:
        _cleanup(run_id)


@posix_only
def test_the_supervisor_has_a_session_of_its_own(store, tmp_path, capsys):
    out = _detach(capsys, tmp_path, 60)
    run_id = _run_id(out)
    try:
        pid = _until(lambda: find_run(run_id).status().get("supervisor_pid"), "the supervisor pid")
        assert os.getsid(pid) != os.getsid(0)
        assert os.getsid(pid) == pid  # it leads its own session, so it has no terminal
        assert f"supervisor pid {pid}" in out.out
    finally:
        _cleanup(run_id)


def test_stop_and_wait_on_a_detached_run(store, tmp_path, capsys):
    out = _detach(capsys, tmp_path, 100000)
    run_id = _run_id(out)
    try:
        _until(lambda: find_run(run_id).state() == "running", "the run to start")
        assert cli.main(["status"]) == 0
        assert run_id in capsys.readouterr().out
        assert cli.main(["stop", run_id]) == 0
        assert cli.main(["wait", run_id, "--timeout", "90"]) == 6
        assert find_run(run_id).state() == "stopped"
    finally:
        _cleanup(run_id)


def test_options_reach_the_run(store, tmp_path, capsys):
    out = _detach(
        capsys,
        tmp_path,
        20,
        "--name",
        "named",
        "--project",
        "proj",
        "--tag",
        "a",
        "--question",
        "does it?",
        "--predict",
        "yes",
    )
    run_id = _run_id(out)
    try:
        _until(lambda: find_run(run_id).state() == "finished", "the run to finish")
        run = find_run(run_id).meta()
        assert (run["name"], run["project"], run["tags"]) == ("named", "proj", ["a"])
        assert (run["question"], run["prediction"]) == ("does it?", "yes")
    finally:
        _cleanup(run_id)


def _processes_mentioning(marker: str) -> list[int]:
    found = []
    for entry in Path("/proc").iterdir():
        if entry.name.isdigit() and int(entry.name) != os.getpid():
            try:
                if marker in (entry / "cmdline").read_bytes().decode(errors="replace"):
                    found.append(int(entry.name))
            except OSError:
                pass
    return found


@posix_only
def test_a_command_that_cannot_start_is_an_error_with_no_id(store, tmp_path, capsys):
    marker = "tt-no-such-program-" + tmp_path.name
    code = cli.main(["run", "--detach", "--", marker, "--flag"])
    out = capsys.readouterr()
    assert code != 0
    assert "could not start" in out.err
    assert out.out == ""  # no run id was printed
    _until(lambda: not _processes_mentioning(marker), "no leftover process", 30)
    # The record of the failed launch is the one a foreground run would leave.
    assert [r.state() for r in list_runs()] == ["failed"]


def test_a_missing_option_is_an_error_with_no_run(store, tmp_path, capsys, monkeypatch):
    monkeypatch.setattr(cli, "_require_intent", lambda args: (_ for _ in ()).throw(SystemExit("x")))
    assert cli.main(["run", "--detach", "--", "python", "-c", "pass"]) == 1
    assert capsys.readouterr().out == ""
    assert list_runs() == []


def _sleeper_popen(monkeypatch, children):
    """Make `spawn` start a child that sleeps instead of being the supervisor."""
    real_popen = detach.subprocess.Popen

    def sleeper(argv, **kwargs):
        child = real_popen([sys.executable, "-c", "import time; time.sleep(600)"], **kwargs)
        children.append(child)
        return child

    monkeypatch.setattr(detach.subprocess, "Popen", sleeper)


def test_a_supervisor_that_never_answers_is_a_timeout(store, tmp_path, monkeypatch):
    monkeypatch.setattr(detach, "START_TIMEOUT_S", 1.0)
    children = []
    _sleeper_popen(monkeypatch, children)
    try:
        with pytest.raises(detach.DetachError, match="did not start within 1 seconds") as caught:
            detach.spawn([], tmp_path / "runs" / "x")
        _until(lambda: children[0].poll() is not None, "the stuck child to be ended", 30)
    finally:
        for child in children:
            if child.poll() is None:
                kill_process_tree(child, grace=1.0)
    assert not (tmp_path / "runs" / "x").exists()
    # The directory is gone, so the message must not send the reader into it.
    assert "supervisor.log" not in str(caught.value)


# A stand-in for the background copy: the real supervisor, which starts the
# training command, but which never says that the run has started.
MUTE_SUPERVISOR = """
import sys
from training_tracker.launcher import cli, detach
detach.report = lambda *args: None
sys.exit(cli.main(["run", *sys.argv[1:]]))
"""

# A training command that has started a helper of its own and says where both are.
WITH_HELPER = """
import os, subprocess, sys, time
helper = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(600)"])
open(sys.argv[1], "w").write(f"{os.getpid()} {helper.pid}")
time.sleep(600)
"""


def _mute_supervisor_popen(monkeypatch, children):
    real_popen = detach.subprocess.Popen

    def mute(argv, **kwargs):
        rest = argv[argv.index("--detached") + 2 :]
        child = real_popen([sys.executable, "-c", MUTE_SUPERVISOR, *rest], **kwargs)
        children.append(child)
        return child

    monkeypatch.setattr(detach.subprocess, "Popen", mute)


@posix_only
@pytest.mark.parametrize("how", ["interrupt", "timeout"])
def test_a_start_that_is_cancelled_ends_the_training_process_too(store, tmp_path, monkeypatch, how):
    script = tmp_path / "helper.py"
    script.write_text(textwrap.dedent(WITH_HELPER), encoding="utf-8")
    pids = tmp_path / "pids.txt"
    children: list = []
    _mute_supervisor_popen(monkeypatch, children)
    real_read = detach.read_json
    interrupted: list[bool] = []

    def read_then_cancel(path, default):
        if pids.is_file() and pids.read_text(encoding="utf-8").count(" ") == 1:
            # Both processes exist: this is the window between the child
            # starting and the supervisor saying so.
            if how == "interrupt" and not interrupted:
                interrupted.append(True)  # once: the clean-up reads files too
                raise KeyboardInterrupt
        return real_read(path, default)

    monkeypatch.setattr(detach, "read_json", read_then_cancel)
    if how == "timeout":
        # Time out once the training process exists, without waiting a minute.
        class Late:
            """`time` as `detach` sees it, with the deadline already passed once the child runs."""

            sleep = staticmethod(time.sleep)

            @staticmethod
            def monotonic():
                started = pids.is_file() and " " in pids.read_text(encoding="utf-8")
                return time.monotonic() + (1e6 if started else 0)

        monkeypatch.setattr(detach, "time", Late)
    try:
        expected = KeyboardInterrupt if how == "interrupt" else detach.DetachError
        with pytest.raises(expected):
            detach.spawn(["--quiet", "--", sys.executable, str(script), str(pids)], tmp_path / "r")
        training, helper = (int(word) for word in pids.read_text(encoding="utf-8").split())
        for pid in (training, helper):
            _until(lambda pid=pid: not pid_alive(pid), f"process {pid} to end", 30)
        _until(lambda: children[0].poll() is not None, "the supervisor to end", 30)
    finally:
        if pids.is_file() and " " in pids.read_text(encoding="utf-8"):
            for word in pids.read_text(encoding="utf-8").split():
                if pid_alive(int(word)):
                    os.kill(int(word), 9)
        for child in children:
            if child.poll() is None:
                kill_process_tree(child, grace=1.0)
    assert not (tmp_path / "r").exists()


def test_json_document(store, tmp_path, capsys):
    out = _detach(capsys, tmp_path, 20, "--json")
    document = json.loads(out.out, parse_constant=lambda token: pytest.fail(f"non-finite {token}"))
    run_id = document["id"]
    try:
        assert set(document) == {"id", "supervisor_pid", "supervisor_log"}
        assert isinstance(document["supervisor_pid"], int)
        assert Path(document["supervisor_log"]).name == detach.SUPERVISOR_LOG
        assert find_run(run_id).id == run_id
    finally:
        _cleanup(run_id)


def test_json_needs_detach(store, capsys):
    with pytest.raises(SystemExit, match="--json is for --detach"):
        cli.main(["run", "--json", "--", "python", "-c", "pass"])


ARGV_RECORDER = """
import json, sys
open(sys.argv[1], "w", encoding="utf-8").write(json.dumps(sys.argv[2:]))
"""


def test_awkward_option_values_and_command_words_reach_the_run(store, tmp_path, capsys):
    script = tmp_path / "argv.py"
    script.write_text(textwrap.dedent(ARGV_RECORDER), encoding="utf-8")
    seen = tmp_path / "argv.json"
    words = ["--detach", "--json", "key=value", "", "two words", 'it\'s "quoted"', "naïve ☃"]
    capsys.readouterr()
    code = cli.main(
        [
            "run",
            "--detach",
            "--json",
            "--name=-exp1",
            '--question=-why? it\'s "odd" ünï',
            "--predict=",
            "--tag=-v1",
            "--tag=a b",
            "--",
            sys.executable,
            str(script),
            str(seen),
            *words,
        ]
    )
    out = capsys.readouterr()
    assert code == 0, out.err
    run_id = json.loads(out.out)["id"]
    try:
        _until(lambda: find_run(run_id).state() == "finished", "the run to finish")
        meta = find_run(run_id).meta()
        assert meta["name"] == "-exp1"
        assert meta["question"] == '-why? it\'s "odd" ünï'
        assert meta["tags"] == ["-v1", "a b"]
        assert json.loads(seen.read_text(encoding="utf-8")) == words
    finally:
        _cleanup(run_id)


def test_every_value_option_is_passed_as_one_word():
    args = cli.build_parser().parse_args(
        ["run", "--detach", "--backend=-b", "--env=-e", "--project=-p", "--group=-g",
         "--baseline=-x", "--tag=-t", "--", "cmd"]
    )  # fmt: skip
    words = cli._child_args(args, ["cmd"], "id")
    assert {"--backend=-b", "--env=-e", "--project=-p", "--group=-g", "--baseline=-x"} <= set(words)
    assert "--tag=-t" in words
    assert "-b" not in words  # never a bare value that argparse would take for a flag


def _json_error(capsys, argv) -> tuple[int, dict]:
    capsys.readouterr()
    try:
        code = cli.main(argv)
    except SystemExit as exc:
        code = exc.code
    out = capsys.readouterr()
    assert "Traceback" not in out.err
    return code, json.loads(out.out)


def test_json_error_for_an_unknown_option(store, capsys):
    code, document = _json_error(
        capsys, ["run", "--detach", "--json", "--bogus", "--", "python", "-c", "pass"]
    )
    assert code == 2
    assert document["error"]["kind"] == "usage"


def test_json_error_when_the_store_cannot_be_written(store, tmp_path, monkeypatch, capsys):
    blocker = tmp_path / "not-a-directory"
    blocker.write_text("x", encoding="utf-8")
    monkeypatch.setenv("TT_HOME", str(blocker))
    code, document = _json_error(
        capsys, ["run", "--detach", "--json", "--", "python", "-c", "pass"]
    )
    assert code == 1
    assert document["error"]["kind"] == "error"


def test_the_command_may_say_detach_and_json_without_turning_json_on(store, capsys):
    # After `--` these words belong to the command, so a plain error stays plain.
    capsys.readouterr()
    code = cli.main(["run", "--detach", "--", "--json", "--detach"])
    out = capsys.readouterr()
    assert code != 0 and out.out == ""


def test_an_environment_that_cannot_be_built_leaves_no_run_directory(store, tmp_path, capsys):
    code, document = _json_error(
        capsys,
        ["run", "--detach", "--json", "-e", f"venv:{tmp_path / 'no-such-venv'}", "--", "python"],
    )
    assert code == 1
    assert document["error"]["kind"] == "error"
    assert list(store.glob("runs/*")) == []  # not even a run left at "created"


def test_a_foreground_run_in_a_missing_environment_says_so_and_leaves_no_run(
    store, tmp_path, capsys
):
    capsys.readouterr()
    missing = tmp_path / "private-project" / "venv-typo"
    code = cli.main(["run", "-e", f"venv:{missing}", "--", "python", "train.py"])
    out = capsys.readouterr()
    assert code == 1
    assert "tt run: the venv environment has no Python interpreter" in out.err
    assert "unexpected error" not in out.err and "Traceback" not in out.err
    assert list(store.glob("runs/*")) == []


def test_a_search_in_a_missing_environment_ends_with_one_line(store, tmp_path, capsys):
    capsys.readouterr()
    code = cli.main(
        ["sweep", "noise", "--seeds", "2", "--metric", "val/loss", "-e",
         f"venv:{tmp_path / 'venv-typo'}", "--", "python", "train.py"]
    )  # fmt: skip
    out = capsys.readouterr()
    assert code != 0
    assert "has no Python interpreter" in out.err
    assert "unexpected error" not in out.err and "Traceback" not in out.err


def test_the_supervisor_log_path_is_absolute(store, tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("TT_HOME", "./relative-store")
    out = _detach(capsys, tmp_path, 5, "--json")
    document = json.loads(out.out)
    try:
        assert Path(document["supervisor_log"]).is_absolute()
        assert Path(document["supervisor_log"]).is_file()
    finally:
        _cleanup(document["id"])


@posix_only
def test_a_first_detached_run_creates_an_owner_only_store(store, tmp_path, monkeypatch, capsys):
    store = tmp_path / "fresh-home"
    monkeypatch.setenv("TT_HOME", str(store))
    out = _detach(capsys, tmp_path, 5)
    run_id = _run_id(out)
    try:
        for directory in (store, store / "runs", store / "runs" / run_id):
            assert directory.stat().st_mode & 0o777 == 0o700, directory
    finally:
        _cleanup(run_id)


@posix_only
def test_a_failed_launch_is_kept_and_named(store, tmp_path, capsys):
    marker = "tt-no-such-program-" + tmp_path.name
    assert cli.main(["run", "--detach", "--", marker]) != 0
    err = capsys.readouterr().err
    (record,) = list_runs()
    assert record.state() == "failed"
    assert f"run {record.id}" in err
    assert record.paths.root.joinpath(detach.SUPERVISOR_LOG).is_file()


@posix_only
def test_what_a_killed_supervisor_leaves_behind(store, tmp_path, capsys):
    out = _detach(capsys, tmp_path, 100000)
    run_id = _run_id(out)
    reader = find_run(run_id)
    try:
        _until(lambda: reader.state() == "running", "the run to start")

        # The script prints once, just after `tt.init`. A kill before that print would leave
        # the print a pipe with no reader: it would raise BrokenPipeError and fail the run.
        def printed() -> bool:
            out = reader.paths.stdout
            return out.is_file() and "hello from the detached run" in out.read_text("utf-8")

        _until(printed, "the script's line")
        supervisor = reader.status()["supervisor_pid"]
        training = reader.status()["pid"]
        os.kill(supervisor, 9)
        # It is this process's child here, so it stays a zombie until reaped.
        os.waitpid(supervisor, 0)
        # The training process is not told. It goes on, and the run still reads as
        # running, so `tt wait` times out (exit 7) instead of reporting a death.
        assert pid_alive(training)
        assert reader.state() == "running"
        assert cli.main(["wait", run_id, "--timeout", "2"]) == 7
        # The documented way out still works for a script that watches for it.
        assert cli.main(["stop", run_id]) == 0
        _until(lambda: reader.state() in ("finished", "stopped"), "the run to stop")
    finally:
        _cleanup(run_id)
