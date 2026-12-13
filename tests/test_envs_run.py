"""Finding tools, carrying a plan out, and checking an environment.

Tools are small Python scripts on a `PATH` the test builds. The real `venv`,
and `uv` and `pixi` when they are installed, are used only in the end-to-end
tests at the bottom, which install no package and use no network.
"""

from __future__ import annotations

import json
import os
import platform
import subprocess
import sys
import threading
import time
import tomllib
from pathlib import Path

import pytest
from envs_support import (
    FAKE_UV,
    calls,
    host_platform,
    link,
    make_machine,
    make_request,
    own_python,
    use_fake_venv,
    write_fake_tool,
)

from training_tracker import settings
from training_tracker._util import pid_alive
from training_tracker.envs import (
    TOOLS,
    Registration,
    Step,
    Tool,
    check,
    detect_tools,
    find_python,
    list_environments,
    on_path,
    plan,
    registry,
    remove,
    run_plan,
    this_machine,
    validate_request,
)
from training_tracker.envs import checker as check_module
from training_tracker.envs import tools as tools_module
from training_tracker.envs.tools import resolve_command
from training_tracker.launcher import envspec
from training_tracker.store import list_runs


@pytest.fixture(autouse=True)
def own_store(store):
    """Every test here has a store of its own: some steps create directories in it."""
    return store


@pytest.fixture
def bin_dir(tmp_path) -> Path:
    return tmp_path / "bin"


# --- finding the tools ------------------------------------------------------------------


def test_tools_are_found_on_the_path_and_asked_for_their_version(bin_dir):
    write_fake_tool(bin_dir, "uv", banner="uv 0.13.6 (329bf9448 2026-10-26 x86_64-pc-windows-msvc)")
    write_fake_tool(bin_dir, "pixi", banner="pixi 0.76.2")
    write_fake_tool(bin_dir, "mamba", banner="2.3.2")
    found = detect_tools(path=str(bin_dir))

    assert tuple(found) == TOOLS == ("uv", "pixi", "venv", "conda", "mamba")
    assert {name: tool.version for name, tool in found.items()} == {
        "uv": "0.13.6",
        "pixi": "0.76.2",
        "venv": platform.python_version(),
        "conda": None,
        "mamba": "2.3.2",
    }
    for name in ("uv", "pixi", "mamba"):
        assert found[name].available and os.path.isabs(found[name].path)
        assert Path(found[name].path).parent == bin_dir
    # venv is part of Python: always there, and it is the interpreter running this.
    assert found["venv"].available and found["venv"].path == sys.executable
    assert found["conda"].as_dict() == {
        "name": "conda",
        "available": False,
        "version": None,
        "site": "https://docs.conda.io/",
    }
    assert found["uv"].as_dict() == {
        "name": "uv",
        "available": True,
        "version": "0.13.6",
        "site": "https://docs.astral.sh/uv/",
    }
    # Each was asked once, with its version flag and nothing else.
    assert calls(bin_dir) == [["--version"]] * 3


def test_a_tool_that_does_not_say_its_version_is_still_a_tool(bin_dir):
    write_fake_tool(bin_dir, "uv", banner="no numbers here")
    program = write_fake_tool(bin_dir, "conda", banner="")
    found = detect_tools(path=str(bin_dir))
    assert found["uv"].available and found["uv"].version is None
    assert found["conda"].available and found["conda"].version is None
    assert tools_module.read_version(str(bin_dir / "missing")) is None
    assert tools_module.read_version(str(program), timeout=0.0001) is None


def test_a_program_in_the_working_directory_is_never_taken_for_a_tool(
    bin_dir, tmp_path, monkeypatch
):
    """A project that arrived from elsewhere may hold a file called uv."""
    planted = tmp_path / "project"
    write_fake_tool(planted, "uv")
    write_fake_tool(planted, "git")
    monkeypatch.chdir(planted)
    bin_dir.mkdir()
    for path in (str(bin_dir), "", ".", os.pathsep.join(["", ".", str(bin_dir)]), "project"):
        assert on_path("uv", path) is None
        assert detect_tools(path=path)["uv"].available is False
    monkeypatch.setenv("PATH", os.pathsep.join([".", ""]))
    assert on_path("uv") is None and on_path("git") is None
    assert calls(planted) == [], "it was not even started"
    # Named in PATH by its full path, the same directory is searched.
    assert on_path("uv", str(planted)) is not None


@pytest.mark.skipif(sys.platform != "win32", reason="batch files are a Windows thing")
def test_a_real_program_is_preferred_over_a_batch_file_anywhere_on_the_path(tmp_path):
    first, second = tmp_path / "condabin", tmp_path / "Scripts"
    first.mkdir()
    second.mkdir()
    (first / "conda.bat").write_text("@echo conda 25.9.1\n", encoding="utf-8")
    (second / "conda.exe").write_bytes(b"")
    path = os.pathsep.join([str(first), str(second)])
    assert on_path("conda", path) == str(second / "conda.exe")
    assert on_path("conda", str(first)) == str(first / "conda.bat")


def name_this_python(directory: Path, version: str) -> None:
    """Put a program called `pythonVERSION` into `directory` that starts this interpreter."""
    directory.mkdir(exist_ok=True)
    if sys.platform == "win32":
        program = directory / f"python{version}.cmd"
        program.write_text(f'@"{sys.executable}" %*\n', encoding="utf-8")
    else:
        program = directory / f"python{version}"
        program.write_text(f'#!/bin/sh\nexec "{sys.executable}" "$@"\n', encoding="utf-8")
        program.chmod(0o755)


def test_an_interpreter_of_another_version_is_found_and_asked_who_it_is(bin_dir):
    version = own_python()
    name_this_python(bin_dir, version)
    found = find_python(version, path=str(bin_dir))
    assert found is not None and os.path.samefile(found, sys.executable)

    # One whose name claims a version it is not is not believed.
    other = "3.9" if version != "3.9" else "3.10"
    name_this_python(bin_dir, other)
    assert find_python(other, path=str(bin_dir)) is None
    assert find_python("3.19", path=str(bin_dir)) is None


def test_this_machine_reads_the_settings_in_effect(bin_dir, tmp_path, store, monkeypatch):
    write_fake_tool(bin_dir, "uv", banner="uv 0.13.6")
    write_fake_tool(bin_dir, "git", banner="git version 2.47.0")
    monkeypatch.setenv("PATH", str(bin_dir))
    roots = [str(tmp_path / "ml"), str(tmp_path / "more")]
    settings.set_value(settings.global_config_path(), "projects.roots", roots)
    machine = this_machine()
    assert machine.platform == host_platform()
    assert machine.tools["uv"].version == "0.13.6" and not machine.tools["pixi"].available
    assert machine.store == store and machine.config_dir == settings.config_dir()
    assert machine.registry == settings.config_dir() / "envs.json"
    assert machine.roots == tuple(Path(root) for root in roots)
    assert machine.project_root is None and machine.cwd == Path.cwd()
    assert machine.git is not None and Path(machine.git).parent == bin_dir
    # The dashboard hands over the tools it found when it started.
    given = {"venv": Tool("venv", sys.executable, "3.12.0")}
    assert this_machine(given).tools is given


# --- carrying out a plan ----------------------------------------------------------------

TALKER = """\
print("line one")
print("line two", file=sys.stderr)
print("last line")
sys.exit(int(os.environ.get("FAKE_EXIT", "0")))
"""

SLEEPER = """\
import subprocess
child = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(120)"])
with open(os.path.join(HERE, "pids.json"), "w", encoding="utf-8") as handle:
    json.dump([os.getpid(), child.pid], handle)
print("started", flush=True)
time.sleep(120)
"""


def run_step(program: Path, *arguments: str, label: str = "Run the tool") -> Step:
    return Step("run", label, argv=(str(program), *arguments))


def all_dead(directory: Path, within: float = 15.0) -> bool:
    """True once neither the fake tool nor the process it started is alive."""
    pids = json.loads((directory / "pids.json").read_text(encoding="utf-8"))
    deadline = time.monotonic() + within
    while time.monotonic() < deadline:
        if not any(pid_alive(pid) for pid in pids):
            return True
        time.sleep(0.1)
    return False


def test_each_step_runs_in_order_and_its_output_reaches_the_log_line_by_line(bin_dir, tmp_path):
    tool = write_fake_tool(bin_dir, "tool", TALKER)
    seen = []
    steps = [
        Step("mkdir", "Make a directory", path=str(tmp_path / "made" / "deeper")),
        run_step(tool, "first", "argument"),
        Step("write", "Write a file", path=str(tmp_path / "made" / "note.txt"), text="hello\n"),
        run_step(tool, "second", label="Run it again"),
    ]
    log: list[str] = []
    result = run_plan(steps, log.append, on_step=lambda *event: seen.append(event))

    assert result.ok and result.state == "done" and result.error is None
    assert [(step.state, step.exit_code) for step in result.steps] == [
        ("done", None),
        ("done", 0),
        ("done", None),
        ("done", 0),
    ]
    assert seen == [
        (0, "running", None),
        (0, "done", None),
        (1, "running", None),
        (1, "done", 0),
        (2, "running", None),
        (2, "done", None),
        (3, "running", None),
        (3, "done", 0),
    ]
    assert calls(bin_dir) == [["first", "argument"], ["second"]]
    assert (tmp_path / "made" / "deeper").is_dir()
    assert (tmp_path / "made" / "note.txt").read_text(encoding="utf-8") == "hello\n"
    # The log: a line for each step, the command of a run step, then what it printed.
    assert log[0] == "== Make a directory"
    assert log[1] == "== Run the tool" and log[2].startswith("$ ") and "first argument" in log[2]
    assert sorted(log[3:6]) == ["last line", "line one", "line two"]
    assert log[6] == "== Write a file" and log[7] == "== Run it again"
    assert all("\n" not in line and "\r" not in line for line in log)


def test_a_step_that_fails_stops_the_plan_and_the_rest_is_skipped(bin_dir, tmp_path, monkeypatch):
    tool = write_fake_tool(bin_dir, "tool", TALKER)
    monkeypatch.setenv("FAKE_EXIT", "3")
    seen = []
    steps = [
        run_step(tool, "fails"),
        run_step(tool, "never"),
        Step("write", "Write a file", path=str(tmp_path / "note.txt"), text="x"),
    ]
    log: list[str] = []
    result = run_plan(steps, log.append, on_step=lambda *event: seen.append(event))

    assert not result.ok and result.state == "failed"
    assert result.error == "Run the tool: tool ended with exit code 3"
    assert [(step.state, step.exit_code) for step in result.steps] == [
        ("failed", 3),
        ("skipped", None),
        ("skipped", None),
    ]
    assert seen == [
        (0, "running", None),
        (0, "failed", 3),
        (1, "skipped", None),
        (2, "skipped", None),
    ]
    assert calls(bin_dir) == [["fails"]] and not (tmp_path / "note.txt").exists()
    assert log[-1] == "!! Run the tool: tool ended with exit code 3"


def test_a_program_that_cannot_be_started_is_a_failed_step(tmp_path):
    result = run_plan([run_step(tmp_path / "missing-program", "x")], lambda line: None)
    assert result.state == "failed" and result.error.startswith("Run the tool: ")
    assert result.steps[0].state == "failed" and result.steps[0].exit_code is None
    assert str(tmp_path) not in result.error, "the reason, not the path"


def test_cancelling_stops_the_command_and_everything_it_started(bin_dir):
    """Run from a thread, as the dashboard does."""
    tool = write_fake_tool(bin_dir, "tool", SLEEPER)
    cancel = threading.Event()
    log: list[str] = []
    outcome = {}
    steps = [run_step(tool, "sleep"), run_step(tool, "never")]
    worker = threading.Thread(
        target=lambda: outcome.update(result=run_plan(steps, log.append, cancel=cancel))
    )
    started = time.monotonic()
    worker.start()
    while "started" not in log and time.monotonic() - started < 30:
        time.sleep(0.05)
    assert "started" in log, "its output arrives while it is still running"
    cancel.set()
    worker.join(timeout=30)

    assert not worker.is_alive()
    result = outcome["result"]
    assert result.state == "cancelled" and result.error == "cancelled"
    assert [step.state for step in result.steps] == ["failed", "skipped"]
    assert all_dead(bin_dir), "the tool and the process it started are both gone"
    assert time.monotonic() - started < 60
    assert calls(bin_dir) == [["sleep"]]


def test_the_time_limit_stops_the_plan_the_same_way(bin_dir, monkeypatch):
    tool = write_fake_tool(bin_dir, "tool", SLEEPER)
    # Stopping a process tree must not depend on what PATH holds, or on the working directory.
    monkeypatch.setenv("PATH", str(bin_dir))
    monkeypatch.chdir(bin_dir)
    write_fake_tool(bin_dir, "taskkill", "sys.exit(0)\n")
    started = time.monotonic()
    result = run_plan(
        [run_step(tool, "sleep"), run_step(tool, "never")], lambda line: None, timeout=2.0
    )
    assert result.state == "timeout" and result.error == "stopped at the time limit"
    assert [step.state for step in result.steps] == ["failed", "skipped"]
    assert all_dead(bin_dir)
    assert 2.0 <= time.monotonic() - started < 60
    assert calls(bin_dir) == [["sleep"]], "the program of that name in the directory was not run"


def test_a_plan_that_was_cancelled_before_it_began_does_nothing(bin_dir, tmp_path):
    tool = write_fake_tool(bin_dir, "tool", TALKER)
    cancel = threading.Event()
    cancel.set()
    steps = [Step("mkdir", "Make a directory", path=str(tmp_path / "made")), run_step(tool, "x")]
    result = run_plan(steps, lambda line: None, cancel=cancel)
    assert result.state == "cancelled"
    assert [step.state for step in result.steps] == ["skipped", "skipped"]
    assert calls(bin_dir) == [] and not (tmp_path / "made").exists()


def test_a_log_that_fails_does_not_stop_the_command(bin_dir):
    tool = write_fake_tool(bin_dir, "tool", TALKER)

    def broken(line: str) -> None:
        raise OSError("the log file is gone")

    assert run_plan([run_step(tool, "x")], broken).ok
    assert calls(bin_dir) == [["x"]]


def test_a_batch_file_is_not_started_with_an_argument_cmd_would_act_on(tmp_path):
    """Checked again where the program is started, whoever made the plan."""
    marker = tmp_path / "ran.txt"
    script = tmp_path / "tool.cmd"
    script.write_text(f'@echo ran > "{marker}"\n', encoding="utf-8")
    for argument in ("a&b", "numpy>=2", "x|y", "%PATH%", "a^b", 'say "hi"', "one\ntwo"):
        result = run_plan([run_step(script, argument)], lambda line: None)
        assert result.state == "failed" and "is a batch file" in result.error
    assert not marker.exists()


def test_a_step_of_an_unknown_kind_is_refused(tmp_path):
    result = run_plan([Step("shell", "Do anything", text="rm -rf /")], lambda line: None)
    assert result.state == "failed" and "unknown kind of step" in result.error


# --- what a write step may do -----------------------------------------------------------


def test_a_file_that_exists_is_never_replaced(tmp_path):
    mine = tmp_path / "train.py"
    mine.write_text("mine\n", encoding="utf-8")
    result = run_plan([Step("write", "Write train.py", path=str(mine), text="theirs\n")], print)
    assert result.state == "failed"
    assert result.error == "Write train.py: the file is there already and is not replaced"
    assert mine.read_text(encoding="utf-8") == "mine\n"
    # Nor is a directory made up for a file: only a mkdir step creates one.
    orphan = tmp_path / "nowhere" / "file.txt"
    assert run_plan([Step("write", "Write", path=str(orphan), text="x")], print).state == "failed"
    assert not orphan.parent.exists()


def test_a_directory_in_the_store_is_private_like_the_rest_of_it(store, tmp_path):
    result = run_plan(
        [
            Step("mkdir", "In the store", path=str(store / "envs")),
            Step("mkdir", "Elsewhere", path=str(tmp_path / "work" / "project")),
        ],
        print,
    )
    assert result.ok and (store / "envs").is_dir() and (tmp_path / "work" / "project").is_dir()
    assert (store / ".gitignore").read_text(encoding="utf-8") == "*\n"
    if os.name != "nt":
        assert (store / "envs").stat().st_mode & 0o777 == 0o700


def record_step(name: str, directory: Path) -> Step:
    record = {
        "tool": "uv",
        "path": str(directory),
        "python": "3.12",
        "torch": "none",
        "created": 1.0,
        "entry": {"venv": str(directory)},
    }
    return Step(
        "write",
        "Record the environment",
        path=str(registry.registry_path()),
        text=json.dumps({name: record}),
    )


def test_the_registry_step_adds_one_entry_and_keeps_the_others(tmp_path):
    base = Path(os.path.realpath(tmp_path))
    assert run_plan([record_step("one", base / "one")], print).ok
    assert run_plan([record_step("two", base / "two")], print).ok
    assert list(registry.read()) == ["one", "two"]
    # Anything but exactly one usable record is refused, and the file stays as it was.
    for text in ("[]", "{}", '{"a": 1, "b": 2}', '{"three": {"tool": "docker"}}', "not json"):
        step = Step("write", "Record", path=str(registry.registry_path()), text=text)
        assert run_plan([step], print).state == "failed", text
    assert list(registry.read()) == ["one", "two"]
    registry.registry_path().write_text("not json", encoding="utf-8")
    result = run_plan([record_step("three", base / "three")], print)
    assert result.state == "failed" and "move it away" in result.error
    assert registry.registry_path().read_text(encoding="utf-8") == "not json"


def registration_step(file: Path, backend: str, directory: Path) -> Step:
    """The last step `plan` makes for an environment that is registered for a backend."""
    request = make_request(
        "uv",
        platform=host_platform(),
        location=str(directory),
        register=Registration(backend, "global", str(file)),
    )
    return plan(request, {"uv": Tool("uv", str(directory / "uv"), "0.13.6")})[-1]


def test_the_registration_step_writes_one_machine_setting(tmp_path):
    file = settings.global_config_path()
    file.write_text("# my settings\n[capture]\ntelemetry = false\n", encoding="utf-8")
    step = registration_step(file, "cpu", tmp_path / "env")
    assert step.kind == "write" and step.path == str(file)
    result = run_plan([step], print)
    assert result.ok and result.registered == "cpu"
    text = file.read_text(encoding="utf-8")
    assert text.startswith("# my settings\n[capture]\ntelemetry = false\n"), "the rest is kept"
    assert tomllib.loads(text)["backends"]["environments"] == {
        "cpu": {"venv": str(tmp_path / "env")}
    }

    # Anything that is not exactly one usable environment entry is refused.
    for text in (
        "store = 'elsewhere'\n",
        "[backends.environments]\ncpu = { venv = 'a' }\ncuda = { venv = 'b' }\n",
        "backends.environments.cpu = { run = 'calc.exe' }\n",
        "backends.environments.cpu = 3\n",
        "not toml",
        "",
    ):
        step = Step("write", "Use the environment", path=str(file), text=text)
        assert run_plan([step], print).state == "failed"
    assert set(tomllib.loads(file.read_text(encoding="utf-8"))) == {"capture", "backends"}


def test_registering_in_a_local_file_follows_the_rules_of_tt_config_set(tmp_path, monkeypatch):
    fresh = tmp_path / "fresh"
    fresh.mkdir()
    monkeypatch.setenv("TT_PROJECT_DIR", str(fresh))
    settings._forget()
    # A local file this step creates is the user's own, and is approved with it.
    step = registration_step(fresh / "tt.local.toml", "rocm", tmp_path / "env")
    assert run_plan([step], print).ok
    assert settings.is_trusted(fresh)
    assert settings.load(refresh=True, quiet=True).get("backends.environments.rocm") == {
        "venv": str(tmp_path / "env")
    }

    # One that was already there may have come with the project: never approved on the way.
    arrived = tmp_path / "arrived"
    arrived.mkdir()
    planted = 'store = "elsewhere"\n'
    (arrived / "tt.local.toml").write_text(planted, encoding="utf-8")
    step = registration_step(arrived / "tt.local.toml", "cpu", tmp_path / "env")
    result = run_plan([step], print)
    assert result.state == "failed" and "has not been approved" in result.error
    assert result.registered is None and not settings.is_trusted(arrived)
    assert (arrived / "tt.local.toml").read_text(encoding="utf-8") == planted


# --- from a request to an environment, with a fake tool ---------------------------------


def test_a_request_is_validated_planned_and_run_with_the_tool_found_on_the_path(
    bin_dir, tmp_path, store
):
    write_fake_tool(bin_dir, "uv", FAKE_UV, banner="uv 0.13.6")
    machine = make_machine(tmp_path, detect_tools(path=str(bin_dir)), store=store)
    data = {
        "name": "demo",
        "tool": "uv",
        "python": "3.12",
        "torch": "cpu",
        "packages": ["einops"],
        "root": "store",
        "path": "",
        "register_as": "cpu",
        "project": None,
    }
    request, problems = validate_request(data, machine, dashboard=True)
    assert problems == []
    steps = plan(request, machine.tools)
    log: list[str] = []
    result = run_plan(steps, log.append)
    assert result.ok and result.registered == "cpu", log

    location = Path(request.location)
    inside = registry.interpreter_in("uv", str(location), host_platform())
    index = ["--default-index", "https://download.pytorch.org/whl/cpu"]
    assert calls(bin_dir) == [
        ["--version"],
        ["venv", str(location), "--python", "3.12"],
        [
            "pip",
            "install",
            "--python",
            inside,
            *(index if host_platform() == "linux" else []),
            "torch",
            "torchvision",
        ],
        ["pip", "install", "--python", inside, "einops"],
    ]
    assert "Creating virtual environment at: " + str(location) in log
    assert "Installed 2 packages" in log, "what a tool writes to its error stream is kept too"
    assert registry.read_marker(location)["name"] == "demo"
    assert registry.read()["demo"]["path"] == str(location)
    assert envspec.for_backend("cpu").path == str(location)
    assert list_environments() == [
        {
            "name": "demo",
            "managed": True,
            "tool": "uv",
            "kind": "venv",
            "location": str(location),
            "exists": True,
            "python": "3.12",
            "torch": "cpu",
            "created": request.created,
            "backends": ["cpu"],
        }
    ]
    # The same request again is refused: the name is taken and the directory is there.
    assert len(validate_request(data, machine, dashboard=True)[1]) == 2

    removal = remove("demo", delete=True)
    assert removal.deleted == [str(location)] and not location.exists()
    assert list_environments() == []


def test_an_installation_that_fails_leaves_an_environment_the_tracker_can_remove(
    bin_dir, tmp_path, monkeypatch
):
    write_fake_tool(bin_dir, "uv", FAKE_UV, banner="uv 0.13.6")
    monkeypatch.setenv("FAKE_INSTALL_EXIT", "2")
    machine = make_machine(tmp_path, detect_tools(path=str(bin_dir)))
    request, problems = validate_request(
        {"name": "demo", "tool": "uv", "packages": ["einops"], "register_as": "cpu"}, machine
    )
    assert problems == []
    result = run_plan(plan(request, machine.tools), lambda line: None)
    assert result.state == "failed" and "uv ended with exit code 2" in result.error
    assert result.registered is None and envspec.for_backend("cpu") is None
    assert [step.state for step in result.steps][-2:] == ["failed", "skipped"]
    # What exists is recorded and marked, so it does not have to be cleaned up by hand.
    assert list(registry.read()) == ["demo"]
    assert remove("demo", delete=True).deleted == [request.location]


# --- where a command is started ---------------------------------------------------------

# Added to a fake tool: note the directory it was started in and what that directory holds.
NOTES_WHERE = """\
with open(os.path.join(HERE, "started-in.jsonl"), "a", encoding="utf-8") as handle:
    handle.write(json.dumps([os.getcwd(), sorted(os.listdir("."))]) + "\\n")
"""


def started_in(directory: Path) -> list[tuple[Path, list[str]]]:
    """Where each fake tool in `directory` was started, and what was in that place."""
    text = (directory / "started-in.jsonl").read_text(encoding="utf-8")
    return [(Path(place), held) for place, held in map(json.loads, text.splitlines())]


def test_no_command_starts_in_a_project_or_beside_the_environment(bin_dir, tmp_path, store):
    """A tool reads files where it starts: uv a uv.toml, pip an archive named like a package.

    So every command starts in a directory of the tracker's own that holds
    nothing, wherever `tt` was typed and wherever the environment goes.
    """
    write_fake_tool(bin_dir, "uv", NOTES_WHERE + FAKE_UV, banner="uv 0.13.6")
    git = write_fake_tool(bin_dir, "git", NOTES_WHERE)
    cloned = Path(os.path.realpath(tmp_path)) / "cloned"
    cloned.mkdir()
    (cloned / "uv.toml").write_text('index-url = "https://example.invalid/simple"\n', "utf-8")
    (cloned / "einops.zip").write_bytes(b"")
    tools = detect_tools(path=str(bin_dir))
    inside = make_machine(tmp_path, tools, store=store, cwd=cloned, project_root=cloned)
    beside = make_machine(tmp_path, tools, store=store, git=str(git))
    for machine, data in (
        # Typed inside a project: the environment goes to its .venv.
        (inside, {"name": "one", "tool": "uv", "packages": ["einops"]}),
        # A new project, with a git repository, in a directory that is already there.
        (beside, {"name": "two", "tool": "uv", "path": "arrived", "project": {"git": True}}),
    ):
        if "project" in data:
            (tmp_path / "arrived").mkdir()
            (tmp_path / "arrived" / "uv.toml").write_text("", encoding="utf-8")
            data["project"]["name"] = "toy"
        request, problems = validate_request(data, machine)
        assert problems == [], problems
        assert run_plan(plan(request, machine.tools), lambda line: None).ok

    assert (cloned / ".venv" / "pyvenv.cfg").is_file()
    assert (tmp_path / "arrived" / ".venv" / "pyvenv.cfg").is_file()
    work = Path(os.path.realpath(store)) / "envs" / ".work"
    places = started_in(bin_dir)
    assert len(places) == 4, "uv venv, uv pip install, git init, uv venv"
    for place, held in places:
        assert place.parent == work and held == [], f"started in {place}, which held {held}"
    # One directory for each plan, and it is gone when the plan has ended.
    assert places[0][0] == places[1][0] != places[2][0] == places[3][0]
    assert list(work.iterdir()) == []


def test_a_file_beside_the_environment_is_never_run_as_code(tmp_path, monkeypatch, store):
    """`python -m venv` looks for `venv` in the directory it starts in before Python's own."""
    use_fake_venv(monkeypatch, tmp_path / "fake")
    ran = tmp_path / "ran.txt"
    machine = make_machine(tmp_path, store=store)
    for name, data in (
        ("first", {"name": "one", "tool": "venv", "path": "first/.venv"}),
        ("second", {"name": "two", "tool": "venv", "path": "second", "project": {"name": "toy"}}),
    ):
        arrived = tmp_path / name
        arrived.mkdir()
        for module in ("venv.py", "runpy.py", "subprocess.py"):
            (arrived / module).write_text(f"open({str(ran)!r}, 'w').close()\n", encoding="utf-8")
        request, problems = validate_request(data, machine)
        assert problems == [], problems
        log: list[str] = []
        result = run_plan(plan(request, machine.tools), log.append)
        assert not ran.exists(), "a file of the directory was run as a Python module"
        assert result.ok, "\n".join(log)
        assert registry.read_marker(arrived / ".venv")["name"] == data["name"]


# --- checking an environment ------------------------------------------------------------


def register_interpreter(name: str, program: Path) -> None:
    record = {
        "tool": "conda",
        "path": str(Path(os.path.realpath(program)).parent),
        "python": own_python(),
        "torch": "none",
        "created": 1.0,
        "entry": {"python": str(program)},
    }
    registry.add(name, record)


def test_check_starts_the_interpreter_with_the_fixed_probe_and_reports(monkeypatch):
    register_interpreter("here", Path(sys.executable))
    settings.set_value(
        settings.global_config_path(), "backends.environments.cpu", {"python": sys.executable}
    )
    started = []
    real_run = check_module.run_command

    def spy(argv, log, **options):
        started.append((list(argv), options))
        return real_run(argv, log, **options)

    monkeypatch.setattr(check_module, "run_command", spy)
    report = check("here")
    assert set(report) == {
        "name",
        "ok",
        "python",
        "torch",
        "backend",
        "device",
        "tracker_importable",
        "error",
    }
    assert report["name"] == "here" and report["ok"] is True and report["error"] is None
    assert report["python"] == platform.python_version()
    assert report["tracker_importable"] is True
    # torch is whatever this interpreter has; without it the three fields are empty.
    if report["torch"] is None:
        assert report["backend"] is None and report["device"] is None
    else:
        assert report["backend"] in ("cpu", "cuda", "rocm", "directml")

    # Exactly one program was started: the interpreter, with the probe as its only argument.
    ((argv, options),) = started
    assert argv == [sys.executable, str(check_module.PROBE)]
    assert check_module.PROBE.name == "probe.py" and check_module.PROBE.is_file()
    # The tracker's own package is on the search path, as it is for a training command.
    search_path = options["env"]["PYTHONPATH"].split(os.pathsep)
    assert str(Path(check_module.PROBE).parents[2]) in search_path
    # A backend is another name for its environment.
    assert check("cpu")["name"] == "here"


def test_check_reports_what_is_wrong_instead_of_raising(bin_dir, tmp_path):
    with pytest.raises(LookupError, match="no environment or backend is called nothing"):
        check("nothing")

    registry.add(
        "gone",
        {
            "tool": "uv",
            "path": str(Path(os.path.realpath(tmp_path)) / "gone"),
            "python": "3.12",
            "torch": "none",
            "created": 1.0,
            "entry": {"venv": str(tmp_path / "gone")},
        },
    )
    report = check("gone")
    assert report["ok"] is False and report["error"].startswith("no interpreter at")
    assert report["python"] is None and report["tracker_importable"] is False

    broken = write_fake_tool(bin_dir, "python", "print('I am not Python')\nsys.exit(3)\n")
    register_interpreter("broken", broken)
    report = check("broken")
    assert report["ok"] is False
    assert report["error"] == "the interpreter ended with exit code 3: I am not Python"

    slow = write_fake_tool(tmp_path / "slow", "python", "time.sleep(20)\n")
    register_interpreter("slow", slow)
    report = check("slow", timeout=1.0)
    assert report["ok"] is False and "did not answer within 1 seconds" in report["error"]


FAKE_TORCH = """\
__version__ = "9.9.9"


class cuda:
    @staticmethod
    def is_available():
        return False


class version:
    hip = None
"""


@pytest.mark.parametrize(
    "torch_source",
    [FAKE_TORCH, 'raise ImportError("DLL load failed: built for another Python")\n'],
    ids=["a torch that imports", "a torch built for another Python"],
)
def test_check_does_not_take_the_trackers_own_torch_for_the_environments(
    tmp_path, monkeypatch, torch_source
):
    """Installed the ordinary way, the tracker lies in a site-packages directory.

    The launcher makes the tracker importable by putting the directory that
    holds it on the search path, and with it everything else in that
    directory. A torch found there is not the environment's own: the
    environment has none, which is what the check has to say, and is fine.
    """
    site = tmp_path / "site-packages"
    (site / "torch").mkdir(parents=True)
    (site / "torch" / "__init__.py").write_text(torch_source, encoding="utf-8")
    link(Path(check_module.PROBE).parents[1], site / "training_tracker")
    monkeypatch.setattr(check_module, "_sdk_path", lambda: str(site))
    register_interpreter("here", Path(sys.executable))

    report = check("here")
    assert report["tracker_importable"] is True, report
    assert (report["torch"], report["backend"], report["device"]) == (None, None, None)
    assert report["error"] is None and report["ok"] is True, report


def test_the_probe_says_when_the_tracker_cannot_be_imported():
    # -I and -S: no PYTHONPATH and no site-packages, so nothing but the standard library.
    result = subprocess.run(
        [sys.executable, "-I", "-S", str(check_module.PROBE)],
        capture_output=True,
        text=True,
        timeout=120,
    )
    answer = check_module._answer(result.stdout.splitlines())
    assert result.returncode == 0 and answer is not None
    assert answer["tracker_importable"] is False and answer["torch"] is None
    assert answer["error"].startswith("training_tracker could not be imported: ")
    assert answer["python"] == platform.python_version()
    assert check_module._answer(["noise", "more noise"]) is None
    assert check_module._answer(["tt-env-probe not json"]) is None
    assert check_module._answer(["tt-env-probe [1, 2]"]) is None


@pytest.mark.parametrize("safe_path", ["", "1"])
def test_the_probe_finds_the_tracker_through_the_search_path_alone(safe_path):
    """-S: no site-packages, so the tracker can only come from PYTHONPATH, as in a new environment.

    With PYTHONSAFEPATH Python does not put the script's directory first on the
    search path. The probe must then leave the first entry alone: it is the tracker.
    """
    env = {key: value for key, value in os.environ.items() if key != "PYTHONSAFEPATH"}
    env["PYTHONPATH"] = str(check_module.PROBE.parents[2])
    if safe_path:
        env["PYTHONSAFEPATH"] = safe_path
    result = subprocess.run(
        [sys.executable, "-S", str(check_module.PROBE)],
        env=env,
        capture_output=True,
        text=True,
        timeout=120,
    )
    answer = check_module._answer(result.stdout.splitlines())
    assert result.returncode == 0 and answer is not None, result.stderr
    assert answer["tracker_importable"] is True and answer["error"] is None, answer


# --- end to end, with the real tools ----------------------------------------------------


def create(data: dict, tmp_path: Path, **machine_changes):
    """Validate, plan and run a request on this machine. Returns the request, result and log."""
    machine = make_machine(tmp_path, detect_tools(), **machine_changes)
    request, problems = validate_request(data, machine)
    assert problems == [], problems
    log: list[str] = []
    result = run_plan(plan(request, machine.tools), log.append, timeout=600)
    return request, result, log


def test_a_real_environment_is_created_with_venv_checked_and_removed(tmp_path):
    """No package is installed: venv sets pip up from what Python brings along."""
    data = {"name": "real", "tool": "venv", "path": "work/env", "register_as": "cpu"}
    request, result, log = create(data, tmp_path)
    assert result.ok, "\n".join(log)

    location = Path(request.location)
    assert location == Path(os.path.realpath(tmp_path)) / "work" / "env"
    assert envspec.venv_python(str(location)).is_file() and (location / "pyvenv.cfg").is_file()
    assert registry.read_marker(location) == {
        "created_by": "training-tracker",
        "tool": "venv",
        "name": "real",
        "created": request.created,
    }
    assert result.registered == "cpu" and envspec.for_backend("cpu").path == str(location)
    (row,) = list_environments()
    assert row["exists"] is True and row["backends"] == ["cpu"] and row["python"] == own_python()

    # The tracker was not installed into it, and can be imported in it all the same.
    report = check("real")
    assert report["ok"] is True, report
    assert report["python"] == platform.python_version() and report["tracker_importable"] is True
    assert report["torch"] is None and report["backend"] is None
    listed = subprocess.run(
        [str(envspec.venv_python(str(location))), "-m", "pip", "list", "--format=json"],
        capture_output=True,
        text=True,
        timeout=300,
    )
    assert "training" not in listed.stdout.lower()

    removal = remove("real", delete=True)
    assert removal.deleted == [str(location)] and removal.unset == [
        "backends.environments.cpu (global)"
    ]
    assert not location.exists() and location.parent.is_dir()
    assert list_environments() == [] and envspec.for_backend("cpu") is None


@pytest.mark.skipif(on_path("uv") is None, reason="uv is not installed")
def test_a_real_environment_is_created_with_uv(tmp_path, monkeypatch):
    # uv must not touch the network or fetch a Python, and keeps its cache in the test's directory.
    monkeypatch.setenv("UV_OFFLINE", "1")
    monkeypatch.setenv("UV_PYTHON_DOWNLOADS", "never")
    monkeypatch.setenv("UV_CACHE_DIR", str(tmp_path / "uv-cache"))
    monkeypatch.setenv("UV_NO_CONFIG", "1")
    data = {"name": "real-uv", "tool": "uv", "python": own_python(), "path": "env"}
    request, result, log = create(data, tmp_path)
    if not result.ok:
        # Without the network uv can only build on a Python that is installed:
        # that it found none is this machine's business. Anything else it says
        # is about the command it was given, which is what this test is for.
        said = "\n".join(log)
        if "No interpreter found" in said or "downloads are set to" in said:
            pytest.skip("uv found no Python of this version without downloading one")
        pytest.fail("uv did not create the environment:\n" + said)

    location = Path(request.location)
    assert envspec.venv_python(str(location)).is_file()
    assert registry.read_marker(location)["tool"] == "uv"
    report = check("real-uv")
    assert report["ok"] is True, report
    assert report["python"].startswith(own_python() + ".")
    assert remove("real-uv", delete=True).deleted == [str(location)]
    assert not location.exists()


@pytest.mark.skipif(on_path("pixi") is None, reason="pixi is not installed")
def test_pixi_creates_its_manifest_in_a_real_project_directory(tmp_path):
    """Only as far as `pixi init`: the next step would ask the network for packages."""
    machine = make_machine(tmp_path, detect_tools())
    data = {"name": "real-pixi", "tool": "pixi", "path": "work", "project": {"name": "work"}}
    request, problems = validate_request(data, machine)
    assert problems == [], problems
    steps = plan(request, machine.tools)
    first_add = next(i for i, step in enumerate(steps) if step.argv[1:2] == ("add",))
    log: list[str] = []
    result = run_plan(steps[:first_add], log.append, timeout=120)
    assert result.ok, "\n".join(log)

    work = Path(request.location)
    assert (work / "pixi.toml").is_file() and (work / "tt.toml").is_file()
    ignored = (work / ".gitignore").read_text(encoding="utf-8").splitlines()
    assert "tt.local.toml" in ignored, "pixi adds to the .gitignore that is there"
    assert registry.read_marker(work)["created_files"] == ["pixi.toml", "pixi.lock"]
    assert list_environments()[0]["exists"] is True
    # Removing it leaves the project alone: train.py is the user's, so the manifest stays too.
    removal = remove("real-pixi", delete=True)
    assert removal.deleted == [str(work / ".tt-env.json")]
    assert removal.left == [
        f"{work / 'pixi.toml'}: the directory also holds AGENTS.md, train.py, tt.toml"
    ]
    assert (work / "train.py").is_file() and (work / "pixi.toml").is_file()


def test_the_script_of_a_new_project_runs_without_pytorch(tmp_path, store):
    machine = make_machine(tmp_path)
    data = {"name": "env", "tool": "venv", "path": "vae", "project": {"name": "my vae"}}
    request, problems = validate_request(data, machine)
    assert problems == [], problems
    scaffold_only = [step for step in plan(request, machine.tools) if step.kind != "run"][:4]
    assert run_plan(scaffold_only, print).ok
    project = Path(request.project.directory)
    assert sorted(entry.name for entry in project.iterdir()) == [
        ".gitignore",
        "train.py",
        "tt.toml",
    ]

    env = {key: value for key, value in os.environ.items() if key != "TT_PROJECT_DIR"}
    result = subprocess.run(
        [sys.executable, "train.py", "epochs=3"],
        cwd=project,
        env=env,
        capture_output=True,
        text=True,
        timeout=300,
    )
    assert result.returncode == 0, result.stderr
    assert "epoch 3/3" in result.stdout and "fitted y = " in result.stdout
    (run,) = list_runs()
    assert run.meta()["project"] == "my vae", "the name comes from the tt.toml that was written"
    assert run.config()["epochs"] == 3 and "val/loss" in run.series() and run.state() == "finished"


def test_a_command_is_found_on_path_and_never_in_the_working_directory(tmp_path, monkeypatch):
    suffix = ".exe" if sys.platform == "win32" else ""
    here, tools = tmp_path / "project", tmp_path / "tools"
    for directory in (here, tools):
        directory.mkdir()
        (directory / f"trainer{suffix}").write_bytes(b"")
        (directory / f"trainer{suffix}").chmod(0o755)
    (here / f"planted{suffix}").write_bytes(b"")
    (here / f"planted{suffix}").chmod(0o755)
    monkeypatch.chdir(here)
    path = os.pathsep.join(["", ".", str(tools)])
    assert resolve_command("trainer", path) == str(tools / f"trainer{suffix}")
    assert resolve_command(f"trainer{suffix}", path) == str(tools / f"trainer{suffix}")
    # Not on PATH: never turned into the file in the working directory, and never handed
    # on as written. Windows would find that file itself, and so would any system through
    # the empty and the relative entry of this PATH.
    with pytest.raises(FileNotFoundError):
        resolve_command("planted", path)
    written = os.path.join(".", "planted")
    assert resolve_command(written, path) == written


def test_an_empty_path_for_the_child_is_not_replaced_by_the_launchers_own(tmp_path, monkeypatch):
    from training_tracker.envs.tools import child_path

    suffix = ".exe" if sys.platform == "win32" else ""
    (tmp_path / f"trainer{suffix}").write_bytes(b"")
    (tmp_path / f"trainer{suffix}").chmod(0o755)
    monkeypatch.setenv("PATH", str(tmp_path))
    assert child_path({"PATH": ""}) == ""
    assert child_path({}) is None
    # Only Windows spells it another way, and there any case is the same variable.
    other = {"Path": "x"}
    assert child_path(other) == ("x" if sys.platform == "win32" else None)
    with pytest.raises(FileNotFoundError):
        resolve_command("trainer", child_path({"PATH": ""}))


def test_path_is_read_as_the_system_reads_it(tmp_path, monkeypatch):
    from training_tracker.envs import tools

    (tmp_path / "trainer.exe").write_bytes(b"")
    (tmp_path / "trainer.exe").chmod(0o755)
    monkeypatch.setattr(tools.sys, "platform", "linux")
    assert tools.child_path({"Path": "x"}) is None and tools.child_path({"PATH": "y"}) == "y"
    monkeypatch.setattr(tools.sys, "platform", "win32")
    assert tools.child_path({"path": "x"}) == "x"
    # An entry with a space in it is often written in quotes there.
    assert tools.on_path("trainer", f'"{tmp_path}"') == str(tmp_path / "trainer.exe")


def test_env_check_looks_for_its_program_on_the_childs_path(tmp_path, monkeypatch):
    from training_tracker.envs import checker

    child_bin = tmp_path / "child-bin"
    child_bin.mkdir()
    program = child_bin / ("starter.exe" if sys.platform == "win32" else "starter")
    program.write_bytes(b"")
    program.chmod(0o755)
    child_env = {"PATH": str(child_bin)}
    monkeypatch.setattr(checker.envspec, "from_config", lambda entry, cwd: entry)
    monkeypatch.setattr(
        checker.envspec, "build", lambda spec, argv, env: (["starter", "run"], dict(child_env))
    )
    # This process's own PATH does not have it: only the child's is asked.
    monkeypatch.setenv("PATH", str(tmp_path / "nowhere"))
    argv, env = checker._command({"pixi": "default"})
    assert argv == [os.path.abspath(program), "run"] and env["PATH"] == str(child_bin)
    # A child with an empty PATH finds nothing, even when this process would.
    monkeypatch.setenv("PATH", str(child_bin))
    child_env["PATH"] = ""
    with pytest.raises(FileNotFoundError, match="starter is not installed"):
        checker._command({"pixi": "default"})
