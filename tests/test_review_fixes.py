"""Defects a review reproduced, each with the test that fails without its fix.

They are kept together because they share a theme: files that arrive from
somewhere else (a cloned project, an imported bundle) must not be able to run
a program, stop a command, or switch on recording the user turned off.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

import training_tracker as tt
from training_tracker import _util, settings
from training_tracker.launcher.cli import main
from training_tracker.paths import runs_dir
from training_tracker.probes import provenance
from training_tracker.store import RunReader, find_run, gc, list_runs

GIT = shutil.which("git")


def write(path: Path, text: str) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(text.encode("utf-8"))
    return path


def load(**kwargs):
    return settings.load(quiet=True, refresh=True, **kwargs)


@pytest.fixture
def project(monkeypatch, tmp_path):
    """A project directory that is the working directory, found the normal way."""
    root = tmp_path / "project"
    root.mkdir()
    monkeypatch.delenv("TT_PROJECT_DIR", raising=False)
    monkeypatch.chdir(root)
    settings._forget()
    settings._TRACKED.clear()
    return root


# --- git must not run a program named by a repository it does not trust ---------------------


def _git(cwd, *args):
    command = [GIT, "-c", "user.name=t", "-c", "user.email=t@example.invalid", *args]
    return subprocess.run(command, cwd=cwd, capture_output=True, text=True)


def _repository_that_runs_a_program(root: Path, marker: Path) -> None:
    """A repository whose own configuration starts a program when git needs a missing object.

    It is a partial clone with a sparse index and one tree object removed, and
    names a shell command as the way to fetch what is missing.
    """
    _git(root, "init", "-q")
    write(root / "keep" / "a.txt", "x")
    write(root / "other" / "b.txt", "y")
    write(root / "tt.toml", 'project = "demo"\n')
    _git(root, "add", "keep", "other", "tt.toml")
    _git(root, "commit", "-q", "-m", "x")
    _git(root, "sparse-checkout", "init", "--cone", "--sparse-index")
    _git(root, "sparse-checkout", "set", "keep")
    tree = _git(root, "rev-parse", "HEAD:other").stdout.strip()
    stored = root / ".git" / "objects" / tree[:2] / tree[2:]
    if stored.exists():
        os.chmod(stored, 0o600)
        stored.unlink()
    for key, value in (
        ("extensions.partialClone", "origin"),
        ("remote.origin.promisor", "true"),
        ("remote.origin.partialclonefilter", "blob:none"),
        ("remote.origin.url", str(root)),
        ("remote.origin.uploadpack", f"touch '{marker.as_posix()}'; false"),
    ):
        _git(root, "config", key, value)
    write(root / "tt.local.toml", 'store = "elsewhere"\n')


@pytest.mark.skipif(GIT is None, reason="needs git")
def test_reading_settings_in_a_hostile_repository_runs_nothing(project, tmp_path):
    marker = tmp_path / "ran.txt"
    _repository_that_runs_a_program(project, marker)

    loaded = load()
    assert loaded.project_root == project
    assert not marker.exists(), "git started the program the repository's configuration names"
    assert loaded.get("store") is None  # and the file is not believed either

    result = _util.run_git(["status", "--porcelain"], project)
    assert result is not None and not marker.exists()
    provenance.git_info(project)
    assert not marker.exists()

    # The same question asked without the precautions does start it, where this
    # git behaves that way: so the test above is not passing by accident.
    subprocess.run(
        [GIT, "ls-files", "--error-unmatch", "--", "tt.local.toml"],
        cwd=project,
        capture_output=True,
        timeout=60,
    )
    if not marker.exists():
        pytest.skip("this git does not fetch missing objects here, so the control did not fire")


def test_on_windows_a_tool_is_started_from_path_and_never_from_the_working_directory(
    monkeypatch, tmp_path
):
    from training_tracker.remote import pull

    here, tools = tmp_path / "project", tmp_path / "tools"
    for directory in (here, tools):
        directory.mkdir()
    for name in ("git.exe", "ssh.exe"):
        (here / name).write_bytes(b"")
        (here / name).chmod(0o755)
    (tools / "ssh.exe").write_bytes(b"")
    (tools / "ssh.exe").chmod(0o755)
    monkeypatch.chdir(here)
    monkeypatch.setattr(_util.sys, "platform", "win32")
    monkeypatch.setenv("PATH", os.pathsep.join(["", ".", str(tools)]))
    started = []

    def run(command, **kwargs):
        started.append(command[0])
        return subprocess.CompletedProcess(command, 0, "", "")

    monkeypatch.setattr(_util.subprocess, "run", run)
    # git lies only in the working directory: it is not started at all.
    assert _util.run_git(["ls-files"], here) is None and started == []
    with pytest.raises(FileNotFoundError):
        pull._run(["scp", "x"])

    class Started(Exception):
        pass

    def popen(command, **kwargs):
        started.append(command[0])
        raise Started

    monkeypatch.setattr(pull.subprocess, "Popen", popen)
    # Only the lookup is Windows here; the process flags are this machine's own.
    monkeypatch.setattr(pull, "own_process_group", lambda: {})
    with pytest.raises(Started):
        pull._run(["ssh", "host"])
    assert started == [str(tools / "ssh.exe")]
    # A dot in a name does not always say its kind, and an entry with a space is quoted.
    (tools / "python3.12.exe").write_bytes(b"")
    (tools / "python3.12.exe").chmod(0o755)
    assert _util.program_on_path("python3.12") == str(tools / "python3.12.exe")
    assert _util.program_on_path("ssh.exe") == str(tools / "ssh.exe")
    # A script of that name earlier on PATH is not a program.
    (here / "python3.12").write_bytes(b"#!/bin/sh")
    (here / "python3.12").chmod(0o755)
    monkeypatch.setenv("PATH", os.pathsep.join([str(here), str(tools)]))
    assert _util.program_on_path("python3.12") == str(tools / "python3.12.exe")
    monkeypatch.setenv("PATH", f'"{tools}"')
    assert _util.program_on_path("ssh") == str(tools / "ssh.exe")


def test_a_tool_is_never_started_through_a_relative_entry_of_path(monkeypatch, tmp_path):
    suffix = ".exe" if sys.platform == "win32" else ""
    here, tools = tmp_path / "project", tmp_path / "tools"
    for directory in (here, tools):
        directory.mkdir()
    (here / f"git{suffix}").write_bytes(b"")
    (here / f"git{suffix}").chmod(0o755)
    monkeypatch.chdir(here)
    monkeypatch.setenv("PATH", os.pathsep.join(["", ".", str(tools)]))
    assert _util.program_on_path("git") is None
    (tools / f"git{suffix}").write_bytes(b"")
    (tools / f"git{suffix}").chmod(0o755)
    assert _util.program_on_path("git") == str(tools / f"git{suffix}")


def test_the_transport_is_stopped_when_it_sends_more_than_a_pull_may_bring(monkeypatch):
    from training_tracker.remote import pull

    echo = "import sys; sys.stdout.buffer.write(sys.stdin.buffer.read()); sys.stderr.write('e' * 9)"
    result = pull._run([sys.executable, "-c", echo], input=b"request", timeout=60)
    assert (result.returncode, result.stdout, result.stderr) == (0, b"request", b"e" * 9)

    monkeypatch.setattr(pull, "MAX_STDERR_BYTES", 4)
    last = "import sys; sys.stderr.write('e' * 9 + 'last')"
    result = pull._run([sys.executable, "-c", last], input=b"", timeout=60)
    # The end of the messages is what is kept, and the loss is said.
    assert result.stderr == b"[tt] earlier messages were dropped\nlast"

    monkeypatch.setattr(pull, "MAX_RESPONSE_BYTES", 1000)
    flood = "import sys; sys.stderr.write('e' * 9); sys.stdout.buffer.write(b'x' * 10_000_000)"
    with pytest.raises(pull.PullError, match="more than one pull may bring"):
        pull._run([sys.executable, "-c", flood], input=b"", timeout=60)


def _running(pid: int) -> bool:
    """Whether the process is still executing: one that is dead and unreaped is not."""
    if not _util.pid_alive(pid):
        return False
    try:
        stat = Path(f"/proc/{pid}/stat").read_text(encoding="utf-8")
    except OSError:
        return True
    return stat.rpartition(")")[2].split()[0] != "Z"


def _holding_child(note: Path, parent_sleeps: int) -> str:
    """A program that starts a child holding its pipes, says who it is, then sleeps."""
    child = "import time; time.sleep(120)"
    return (
        "import os, pathlib, subprocess, sys, time; "
        f"p = subprocess.Popen([sys.executable, '-c', {child!r}]); "
        f"t = pathlib.Path({str(note) + '.part'!r}); t.write_text(str(p.pid)); "
        f"os.replace(t, {str(note)!r}); time.sleep({parent_sleeps})"
    )


def test_a_transport_that_does_not_answer_is_stopped_with_what_it_started(tmp_path):
    import time

    from training_tracker.remote import pull

    note = tmp_path / "child.pid"
    pid = None
    try:
        with pytest.raises(subprocess.TimeoutExpired):
            command = [sys.executable, "-c", _holding_child(note, 120)]
            pull._run(command, input=b"x" * 1_000_000, timeout=10)
        pid = int(note.read_text())
        deadline = time.monotonic() + 20
        while _running(pid) and time.monotonic() < deadline:
            time.sleep(0.1)
        assert not _running(pid), "what the transport started is stopped with it"
    finally:
        if pid is not None and _running(pid):
            os.kill(pid, 9)


def test_an_answer_still_held_open_after_the_transport_ended_is_not_read(tmp_path):
    from training_tracker.remote import pull

    # The transport ends at once; what it started keeps the pipes. The answer could still
    # grow, so it is refused, and nothing is signalled: the leader's number is no longer its own.
    note = tmp_path / "child.pid"
    try:
        with pytest.raises(pull.PullError, match="still holds its output"):
            pull._run([sys.executable, "-c", _holding_child(note, 0)], input=b"", timeout=60)
    finally:
        if note.is_file() and _running(int(note.read_text())):
            os.kill(int(note.read_text()), 9)


def test_git_is_given_no_way_to_start_a_program(monkeypatch, tmp_path):
    seen = {}

    def run(command, **kwargs):
        seen.update(command=command, env=kwargs["env"], stdin=kwargs["stdin"])
        return subprocess.CompletedProcess(command, 0, "", "")

    monkeypatch.setattr(_util.subprocess, "run", run)
    monkeypatch.setattr(_util, "program_on_path", lambda name: f"/tools/{name}")
    _util.run_git(["ls-files"], tmp_path)
    assert Path(seen["command"][0]).stem == "git"
    assert seen["command"][1:7] == [
        "-c",
        "core.fsmonitor=false",
        "-c",
        "protocol.allow=never",
        "-c",
        "safe.bareRepository=explicit",
    ]
    assert seen["env"]["GIT_NO_LAZY_FETCH"] == "1" and seen["env"]["GIT_ALLOW_PROTOCOL"] == ""
    assert seen["env"]["GIT_TERMINAL_PROMPT"] == "0"
    assert seen["stdin"] is subprocess.DEVNULL

    def missing(command, **kwargs):
        raise FileNotFoundError("git")

    monkeypatch.setattr(_util.subprocess, "run", missing)
    assert _util.run_git(["ls-files"], tmp_path) is None


def test_the_recorded_patch_never_uses_an_external_diff_program(monkeypatch, tmp_path):
    calls = []

    def fake(args, cwd):
        calls.append(args)
        return subprocess.CompletedProcess(
            args,
            0,
            stdout={"rev-parse": str(tmp_path), "status": " M file"}.get(args[0], ""),
        )

    monkeypatch.setattr(provenance, "run_git", fake)
    provenance.git_info(tmp_path)
    (diff,) = [args for args in calls if args[0] == "diff"]
    assert "--no-ext-diff" in diff and "--no-textconv" in diff


# --- settings never stop a run ----------------------------------------------------------------


def test_a_settings_file_nested_too_deeply_is_ignored_not_fatal(project):
    write(project / "tt.toml", "x = " + "[" * 5000 + "]" * 5000 + "\n")
    loaded = load()
    assert loaded.get("capture.telemetry") is True
    assert len(loaded.warnings) == 1 and loaded.warnings[0].startswith("tt.toml is ignored")


def test_a_huge_settings_file_is_ignored(project):
    write(project / "tt.toml", "# padding\n" * 200_000)
    loaded = load()
    assert any("larger than a settings file" in message for message in loaded.warnings)


def test_a_home_directory_that_does_not_exist_is_a_bad_value_not_a_crash(project, monkeypatch):
    def no_such_user(self):
        raise RuntimeError("Could not determine home directory.")

    monkeypatch.setattr(Path, "expanduser", no_such_user)
    clean, problems = settings.validate({"run": {"config": "~nobody/x.toml"}}, "project")
    assert clean == {} and len(problems) == 1
    assert settings.validate_value("datasets.toy", "~nobody/data")[0] is None


def test_an_unexpected_failure_while_building_falls_back_to_defaults(project, monkeypatch):
    write(project / "tt.toml", 'project = "demo"\n')

    def explode(*args, **kwargs):
        raise MemoryError()

    monkeypatch.setattr(settings, "validate", explode)
    loaded = load()
    assert loaded.get("project") == "" and loaded.get("capture.telemetry") is True
    assert any("could not be read (MemoryError)" in message for message in loaded.warnings)


# --- a project's file cannot switch recording back on -----------------------------------------

EVERYTHING_ON = (
    "[capture]\nhost_details = true\nenv_vars = true\npackages = true\ngit_patch = true\n"
    "stdout = true\ntelemetry = true\nstep_timing = true\ntiming_every = 5\n"
)
OFF = "[capture]\nhost_details = false\nenv_vars = false\npackages = false\ngit_patch = false\n"


@pytest.mark.parametrize("name", ["tt.toml", "tt.local.toml"])
def test_a_file_that_came_with_a_project_cannot_turn_capture_back_on(project, name):
    write(settings.global_config_path(), OFF)
    write(project / name, EVERYTHING_ON)  # the local file is not approved here
    loaded = load()
    for key in ("host_details", "env_vars", "packages", "git_patch"):
        assert loaded.get(f"capture.{key}") is False, key
        assert any(f"'capture.{key}'" in message for message in loaded.warnings), key
    # What the user left on stays on, and a number is not a switch.
    assert loaded.get("capture.stdout") is True and loaded.get("capture.timing_every") == 5


def test_the_users_own_files_can_turn_capture_on_and_a_project_can_turn_it_off(project):
    write(settings.global_config_path(), OFF)
    write(project / "tt.toml", "[capture]\ntelemetry = false\n")
    write(project / "tt.local.toml", "[capture]\nhost_details = true\n")
    settings.trust_project(project)
    loaded = load()
    assert loaded.warnings == []
    assert loaded.get("capture.host_details") is True  # an approved local file is the user's own
    assert loaded.get("capture.telemetry") is False  # turning something off is always allowed
    assert loaded.get("capture.packages") is False


# --- a local file under another letter case ---------------------------------------------------


def test_a_local_file_named_in_another_letter_case_is_not_believed(project):
    write(project / "TT.LOCAL.TOML", 'store = "elsewhere"\n[capture]\ntelemetry = false\n')
    settings.trust_project(project)
    if not (project / "tt.local.toml").is_file():
        pytest.skip("this file system tells letter case apart, so the file is simply not read")
    loaded = load()
    assert loaded.get("store") is None
    assert loaded.get("capture.telemetry") is False  # portable settings still apply
    assert any("letter case" in message for message in loaded.warnings)

    (project / "TT.LOCAL.TOML").rename(project / "tt.local.toml")
    assert load().get("store") == str(project / "elsewhere")


# --- records that came from someone else's bundle ---------------------------------------------


def _run(name="a"):
    run = tt.init(project="p", name=name, config={}, argv=[])
    run.checkpoints.save({"w": 1}, step=1, metrics={"val/loss": 0.5})
    run.finish()
    return RunReader(run.dir)


@pytest.mark.parametrize(
    "created", [10**400, -(10**400), "1e999", True, None, [1], {"a": 1}, float("nan")]
)
def test_a_crafted_creation_time_does_not_stop_commands(store, created, capsys):
    good, crafted = _run("good"), _run("crafted")
    meta = json.loads(crafted.paths.run_json.read_text(encoding="utf-8"))
    meta["created"] = created
    crafted.paths.run_json.write_text(json.dumps(meta), encoding="utf-8")

    assert {reader.id for reader in list_runs()} == {good.id, crafted.id}
    assert find_run(good.id).id == good.id
    assert main(["ls"]) == 0 and good.id in capsys.readouterr().out
    # The finished fake represents a writer that has exited.
    status = crafted.status()
    status.update(pid=None, supervisor_pid=None)
    crafted.paths.status_json.write_text(json.dumps(status), encoding="utf-8")
    assert main(["rm", crafted.id]) == 0
    assert [reader.id for reader in list_runs()] == [good.id]


def test_the_index_survives_a_crafted_number(store):
    from training_tracker.server.indexer import _number

    assert _number(10**400) is None and _number(-(10**400)) is None
    assert _number(3) == 3.0 and _number(True) is None and _number("NaN") != _number("NaN")


@pytest.mark.parametrize("content", ["[1, 2]", '"text"', "7", "null", "{not json"])
def test_records_of_the_wrong_kind_read_as_empty(store, content, capsys):
    good, crafted = _run("good"), _run("crafted")
    for path in (
        crafted.paths.provenance_json,
        crafted.paths.status_json,
        crafted.paths.config_json,
        crafted.paths.launch_json,
    ):
        path.write_text(content, encoding="utf-8")
    assert crafted.provenance() == {} and crafted.status() == {} and crafted.config() == {}
    assert crafted.launch() == {} and crafted.is_imported() is False
    assert main(["ls"]) == 0 and good.id in capsys.readouterr().out
    assert gc.plan(store)["totals"]["runs_examined"] >= 1

    crafted.paths.run_json.write_text(content, encoding="utf-8")
    assert RunReader(crafted.paths.root).meta()["id"] == crafted.id
    assert main(["ls"]) == 0


@pytest.mark.parametrize(
    "block",
    [[1], "x", {"checkpoints": [1]}, {"checkpoints": "x"}, {"checkpoints": {"best_metric": 3}}],
)
def test_cleanup_ignores_a_crafted_settings_block_and_project(store, block):
    reader = _run()
    record = json.loads(reader.paths.provenance_json.read_text(encoding="utf-8"))
    record["settings"] = block
    reader.paths.provenance_json.write_text(json.dumps(record), encoding="utf-8")
    meta = json.loads(reader.paths.run_json.read_text(encoding="utf-8"))
    meta["project"] = ["not", "a", "name"]
    reader.paths.run_json.write_text(json.dumps(meta), encoding="utf-8")
    found = gc.plan(store, gc.Policy(older_than_days=0, keep_last=0))
    (run,) = found["runs"]
    assert run["project"] == "unsorted"
    assert run["kept"] == [{"file": run["kept"][0]["file"], "why": "best"}]  # val/loss fallback


# --- credentials in recorded environment variables --------------------------------------------


def test_a_credential_in_a_recorded_variable_is_not_written(store, monkeypatch):
    monkeypatch.setenv("TT_API_KEY", "abcdefghijklmnopqrstuvwxyz012345")
    monkeypatch.setenv("TT_SERVICE_TOKEN", "s3cr3t-value-that-must-not-land")
    monkeypatch.setenv("PYTORCH_ENABLE_SOMETHING", "1")
    run = tt.init(project="p", config={}, argv=[])
    run.finish()
    text = "".join(
        path.read_text(encoding="utf-8", errors="replace")
        for path in Path(run.dir).rglob("*")
        if path.is_file()
    )
    assert "abcdefghijklmnopqrstuvwxyz012345" not in text
    assert "s3cr3t-value-that-must-not-land" not in text
    recorded = RunReader(run.dir).provenance()["env_vars"]
    assert recorded["PYTORCH_ENABLE_SOMETHING"] == "1"
    assert recorded["TT_API_KEY"] == "<redacted>"


# --- a record written without local paths cannot be relaunched --------------------------------


def test_resume_refuses_a_run_recorded_without_host_details(store, tmp_path, monkeypatch):
    write(settings.global_config_path(), "[capture]\nhost_details = false\n")
    settings._forget()
    script = write(tmp_path / "work" / "train.py", "print('trained')\n")
    monkeypatch.chdir(script.parent)
    assert main(["run", "--quiet", "--", sys.executable, str(script), f"data={tmp_path}"]) == 0
    (reader,) = list_runs()
    launch = reader.launch()
    assert launch["relaunchable"] is False and "cwd" not in launch
    assert str(tmp_path) not in json.dumps(launch)

    # Another directory with a script of the same name: resuming must not run it.
    other = write(tmp_path / "other" / "train.py", "open('ran.txt', 'w').close()\n").parent
    monkeypatch.chdir(other)
    with pytest.raises(SystemExit, match="cannot be relaunched from its record"):
        main(["resume", reader.id])
    assert not (other / "ran.txt").exists()
    assert runs_dir().is_dir() and len(list_runs()) == 1
