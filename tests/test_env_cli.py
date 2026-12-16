"""`tt env` and `tt project`, through the command line's own entry point.

The tools are fake programs on a `PATH` the test builds, except in the last
test, which creates a real environment with venv.
"""

from __future__ import annotations

import json
import os
import platform
import sys
import tomllib
from pathlib import Path

import pytest
from envs_support import FAKE_GIT, FAKE_UV, calls, host_platform, own_python, write_fake_tool

from training_tracker import envs, settings
from training_tracker.envs import registry
from training_tracker.launcher import envspec
from training_tracker.launcher.cli import _tilde, main


@pytest.fixture
def bin_dir(tmp_path, monkeypatch, store) -> Path:
    """A `PATH` that holds a fake uv and a fake git and nothing else."""
    directory = tmp_path / "bin"
    write_fake_tool(directory, "uv", FAKE_UV, banner="uv 0.13.6")
    write_fake_tool(directory, "git", FAKE_GIT, banner="git version 2.47.0")
    monkeypatch.setenv("PATH", str(directory))
    return directory


@pytest.fixture
def work(tmp_path, monkeypatch, bin_dir) -> Path:
    """An empty working directory, outside any project."""
    directory = Path(os.path.realpath(tmp_path)) / "work"
    directory.mkdir()
    monkeypatch.chdir(directory)
    return directory


def tool_calls(bin_dir: Path) -> list[list[str]]:
    """What the fake tools were asked to do, apart from saying their version."""
    return [call for call in calls(bin_dir) if call != ["--version"]]


def refusal(arguments: list[str]) -> str:
    """The message a command ends with when it refuses."""
    with pytest.raises(SystemExit) as stopped:
        main(arguments)
    assert isinstance(stopped.value.code, str), "a refusal says why"
    return stopped.value.code


# --- tt env tools -----------------------------------------------------------------------


@pytest.mark.parametrize("target", [None, "gfx1100"])
def test_windows_rocm_cli_discovers_hardware_only_when_needed(work, monkeypatch, capsys, target):
    from dataclasses import replace

    from training_tracker.probes import hardware

    machine = replace(envs.this_machine(), platform="win32", find_gpu=lambda: None)
    monkeypatch.setattr(envs, "this_machine", lambda: machine)
    probed = []

    def system_info():
        probed.append(True)
        return {"gpu": "AMD Radeon RX 5700 XT"}

    monkeypatch.setattr(hardware, "system_info", system_info)
    arguments = ["env", "create", "demo", "--tool", "uv", "--torch", "rocm", "--dry-run"]
    if target:
        arguments += ["--gpu-target", target]
    assert main(arguments) == 0
    captured = capsys.readouterr()
    assert f"torch[device-{target or 'gfx1010'}]" in captured.out
    assert probed == ([] if target else [True])
    if target is None:
        assert "Recognised GPU AMD Radeon RX 5700 XT; selected target gfx1010" in captured.err


def test_project_gpu_target_requires_a_tool(work):
    assert "--gpu-target" in refusal(["project", "new", "demo", "--gpu-target", "gfx1010"])


def test_tools_shows_what_is_installed_and_which_builds_apply(work, capsys):
    assert main(["env", "tools"]) == 0
    out = capsys.readouterr().out
    lines = out.splitlines()
    assert lines[0].split() == ["TOOL", "VERSION", "FOUND"]
    assert [line.split()[0] for line in lines[2:7]] == ["uv", "pixi", "venv", "conda", "mamba"]
    assert lines[2].split()[1] == "0.13.6"
    assert "not installed (see https://docs.conda.io/)" in lines[5]
    assert lines[4].split()[1] == platform.python_version()
    for name in ("none", "cpu", "cuda", "rocm", "directml"):
        assert any(line.split()[:1] == [name] for line in lines[8:]), name
    if sys.platform == "win32":
        assert "--gpu-target gfxNNNN" in out and "TheRock" in out
    else:
        assert "unavailable: " in out, "a build that does not apply is listed with the reason"

    assert main(["env", "tools", "--json"]) == 0
    data = json.loads(capsys.readouterr().out)
    assert set(data) == {
        "platform",
        "tools",
        "presets",
        "python_versions",
        "default_python",
        "backends",
        "limits",
        "package_sets",
    }
    assert data["platform"] == host_platform()
    assert [tool["name"] for tool in data["tools"]] == ["uv", "pixi", "venv", "conda", "mamba"]
    assert data["tools"][0] == {
        "name": "uv",
        "available": True,
        "version": "0.13.6",
        "site": "https://docs.astral.sh/uv/",
    }
    assert data["tools"][3]["available"] is False and data["tools"][3]["version"] is None
    assert [preset["name"] for preset in data["presets"]] == [
        "none",
        "cpu",
        "cuda",
        "rocm",
        "xpu",
        "directml",
    ]
    assert data["default_python"] == "3.12" and "3.12" in data["python_versions"]
    assert data["backends"] == ["rocm", "cuda", "xpu", "directml", "mps", "cpu"]
    assert data["limits"] == {"max_packages": 40, "timeout_seconds": 1800}


# --- tt env create ----------------------------------------------------------------------


def test_a_dry_run_prints_the_commands_and_runs_nothing(work, bin_dir, store, capsys):
    arguments = ["env", "create", "demo", "--tool", "uv", "--torch", "cpu", "--with", "einops"]
    assert main([*arguments, "--register-as", "cpu", "--dry-run"]) == 0
    lines = capsys.readouterr().out.splitlines()

    location = Path(os.path.realpath(store)) / "envs" / "demo"
    uv = str(bin_dir / ("uv.cmd" if sys.platform == "win32" else "uv"))
    inside = registry.interpreter_in("uv", str(location), host_platform())
    commands = [line for line in lines if not line.startswith("#")]
    assert commands[0].split() == [uv, "venv", str(location), "--python", "3.12"]
    assert commands[1].split()[:5] == [uv, "pip", "install", "--python", inside]
    assert commands[1].split()[-2:] == ["torch", "torchvision"]
    assert commands[2].split() == [uv, "pip", "install", "--python", inside, "einops"]
    assert len(commands) == 3
    notes = [line for line in lines if line.startswith("#")]
    assert notes[0] == f"# create the directory {location.parent}"
    assert notes[1].startswith(f"# write {location / '.tt-env.json'}")
    assert notes[2].startswith(f"# write {registry.registry_path()}")
    assert notes[3].startswith(f"# write {settings.global_config_path()}")
    assert "backends.environments.cpu" in notes[3] and len(notes) == 4

    # Nothing ran and nothing was written: not the environment, not a record, not a setting.
    assert tool_calls(bin_dir) == []
    assert not location.parent.exists() and not registry.registry_path().exists()
    assert not settings.global_config_path().exists()


def test_a_named_set_adds_its_packages_after_pytorch(work, bin_dir, store, capsys):
    arguments = ["env", "create", "demo", "--tool", "uv", "--set", "analysis"]
    assert main([*arguments, "--with", "einops", "captum", "--dry-run"]) == 0
    lines = capsys.readouterr().out.splitlines()
    installs = [line for line in lines if " pip install " in line]
    # One install line: the set, then --with, and captum only once.
    assert len(installs) == 1
    assert installs[0].endswith(" captum shap scikit-learn umap-learn matplotlib einops")
    assert tool_calls(bin_dir) == []

    assert main(["env", "tools"]) == 0
    listed = capsys.readouterr().out
    assert "Sets of extra packages (--set):" in listed
    assert "analysis  captum shap scikit-learn umap-learn matplotlib" in listed
    assert main(["env", "tools", "--json"]) == 0
    sets = json.loads(capsys.readouterr().out)["package_sets"]
    assert sets["analysis"]["packages"][0] == "captum" and list(sets) == ["analysis"]

    with pytest.raises(SystemExit):  # a set that does not exist is refused before anything runs
        main(["env", "create", "demo", "--tool", "uv", "--set", "everything", "--dry-run"])
    capsys.readouterr()


def test_create_runs_the_plan_and_says_how_to_use_the_environment(work, bin_dir, store, capsys):
    arguments = ["env", "create", "demo", "--tool", "uv", "--with", "einops", "numpy"]
    assert main([*arguments, "--register-as", "cpu"]) == 0
    out = capsys.readouterr().out

    location = Path(os.path.realpath(store)) / "envs" / "demo"
    inside = registry.interpreter_in("uv", str(location), host_platform())
    assert tool_calls(bin_dir) == [
        ["venv", str(location), "--python", "3.12"],
        ["pip", "install", "--python", inside, "einops", "numpy"],
    ]
    # Each step is named, each command is shown, and the tool's output is passed on.
    assert "== Create the environment" in out and "Creating virtual environment at:" in out
    assert "== Mark the directory as created by the tracker" in out
    assert _tilde(f"Created environment demo with uv in {location}") in out
    assert "tt env check demo" in out and "tt run --backend cpu -- python train.py" in out

    assert registry.read_marker(location)["name"] == "demo"
    assert registry.read()["demo"]["python"] == "3.12"
    assert envspec.for_backend("cpu").path == str(location)
    assert (store / ".gitignore").read_text(encoding="utf-8") == "*\n", "the store stays private"

    assert main(["env", "list", "--json"]) == 0
    listed = json.loads(capsys.readouterr().out)
    assert list(listed) == ["envs"] and len(listed["envs"]) == 1
    assert listed["envs"][0] == {
        "name": "demo",
        "managed": True,
        "tool": "uv",
        "kind": "venv",
        "location": _tilde(str(location)),
        "exists": True,
        "python": "3.12",
        "torch": "none",
        "created": registry.read()["demo"]["created"],
        "backends": ["cpu"],
    }
    assert main(["env", "list"]) == 0
    table = capsys.readouterr().out.splitlines()
    assert table[0].split()[:4] == ["NAME", "TOOL", "KIND", "PYTHON"]
    assert table[2].split()[:6] == ["demo", "uv", "venv", "3.12", "none", "cpu"]


def test_without_a_registration_the_summary_names_the_environment_itself(work, store, capsys):
    assert main(["env", "create", "demo", "--tool", "uv", "--path", "envs/demo"]) == 0
    out = capsys.readouterr().out
    location = work / "envs" / "demo"
    assert _tilde(f"tt run -e venv:{location} -- python train.py") in out
    assert envspec.from_flag(f"venv:{location}").path == str(location)
    # Its name alone finds it too; `pixi:` still means a pixi environment of that name.
    assert envspec.from_flag("demo") == envspec.from_flag(f"venv:{location}")
    assert envspec.from_flag("pixi:demo") == envspec.EnvSpec("pixi", name="demo")
    assert envspec.from_flag("other") == envspec.EnvSpec("pixi", name="other")
    assert not settings.global_config_path().exists()


def test_every_problem_of_a_request_is_listed(work, bin_dir):
    message = refusal(
        [
            "env",
            "create",
            "../demo",
            "--tool",
            "conda",
            "--python",
            "2.7",
            "--with",
            "git+https://example.org/x.git",
            "numpy",
            "--register-as",
            "a.b",
        ]
    )
    lines = message.splitlines()
    assert lines[0] == "tt env create: 5 things need to change"
    assert all(line.startswith("  - ") for line in lines[1:]) and len(lines) == 6
    for words in (
        "the name must start",
        "conda is not installed",
        "the Python version must be written like 3.12",
        "git+https://example.org/x.git",
        "the backend to register for",
    ):
        assert any(words in line for line in lines[1:]), words
    assert tool_calls(bin_dir) == [] and not registry.registry_path().exists()


def test_one_problem_is_said_in_one_line(work, bin_dir):
    assert refusal(["env", "create", "demo", "--tool", "pixi"]) == (
        "tt env create: pixi is not installed: it was not found on PATH (see https://pixi.sh/)"
    )
    other = "3.9" if own_python() != "3.9" else "3.10"
    message = refusal(["env", "create", "demo", "--tool", "venv", "--python", other])
    assert message.startswith(f"tt env create: no Python {other} was found on this machine")
    assert "\n" not in message
    # A tool or build that does not exist at all is refused by the argument parser.
    for arguments in (["--tool", "docker"], ["--tool", "uv", "--torch", "tensorflow"]):
        with pytest.raises(SystemExit) as stopped:
            main(["env", "create", "demo", *arguments])
        assert stopped.value.code == 2
    assert tool_calls(bin_dir) == []


def test_a_failed_installation_says_how_to_remove_what_was_created(
    work, bin_dir, store, monkeypatch, capsys
):
    monkeypatch.setenv("FAKE_INSTALL_EXIT", "1")
    message = refusal(["env", "create", "demo", "--tool", "uv", "--with", "einops"])
    assert message.splitlines() == [
        "tt env create: Install the extra packages: uv ended with exit code 1",
        "What was created is recorded as demo: `tt env remove demo --delete` removes it.",
    ]
    location = Path(os.path.realpath(store)) / "envs" / "demo"
    assert location.is_dir() and list(registry.read()) == ["demo"]
    capsys.readouterr()
    assert main(["env", "remove", "demo", "--delete"]) == 0
    assert not location.exists() and registry.read() == {}


# --- registering for a backend ----------------------------------------------------------


@pytest.fixture
def project(tmp_path, monkeypatch, bin_dir) -> Path:
    """A project directory that is the working directory."""
    directory = Path(os.path.realpath(tmp_path)) / "project"
    directory.mkdir()
    (directory / "tt.toml").write_text('project = "demo"\n', encoding="utf-8")
    monkeypatch.setenv("TT_PROJECT_DIR", str(directory))
    monkeypatch.chdir(directory)
    settings._forget()
    return directory


def test_inside_a_project_the_environment_and_its_setting_stay_in_the_project(project, capsys):
    assert main(["env", "create", "demo", "--tool", "uv", "--register-as", "rocm"]) == 0
    assert (project / ".venv" / "pyvenv.cfg").is_file(), "the project's own .venv"
    # A machine setting: it went to the local file, which this command created and approved.
    local = tomllib.loads((project / "tt.local.toml").read_text(encoding="utf-8"))
    assert local == {"backends": {"environments": {"rocm": {"venv": str(project / ".venv")}}}}
    assert settings.is_trusted(project)
    assert not settings.global_config_path().exists()
    assert "rocm" not in (project / "tt.toml").read_text(encoding="utf-8")
    assert envspec.for_backend("rocm").path == str(project / ".venv")


def test_global_and_local_choose_the_file(project):
    assert main(["env", "create", "one", "--tool", "uv", "--register-as", "cpu", "--global"]) == 0
    assert not (project / "tt.local.toml").exists() and not settings.is_trusted(project)
    stored = tomllib.loads(settings.global_config_path().read_text(encoding="utf-8"))
    assert stored["backends"]["environments"]["cpu"] == {"venv": str(project / ".venv")}

    arguments = ["env", "create", "two", "--tool", "uv", "--path", "second"]
    assert main([*arguments, "--register-as", "cuda", "--local"]) == 0
    local = tomllib.loads((project / "tt.local.toml").read_text(encoding="utf-8"))
    assert local["backends"]["environments"] == {"cuda": {"venv": str(project / "second")}}

    alone = ["env", "create", "three", "--tool", "uv", "--path", "third", "--global"]
    assert "--register-as" in refusal(alone)
    with pytest.raises(SystemExit) as stopped:
        main([*arguments, "--register-as", "x", "--global", "--local"])
    assert stopped.value.code == 2


def test_a_local_file_that_was_already_there_is_never_approved_as_a_side_effect(project, bin_dir):
    """It may have arrived with the project. Nothing is created, and nothing is approved."""
    planted = 'store = "elsewhere"\n[backends.environments]\ncpu = { python = "./planted" }\n'
    (project / "tt.local.toml").write_text(planted, encoding="utf-8")
    message = refusal(["env", "create", "demo", "--tool", "uv", "--register-as", "rocm"])
    assert message.startswith("tt env create: the environment cannot be registered for rocm:")
    assert "has not been approved" in message and "tt config trust" in message
    assert not settings.is_trusted(project)
    assert (project / "tt.local.toml").read_text(encoding="utf-8") == planted
    assert not (project / ".venv").exists() and tool_calls(bin_dir) == []
    assert registry.read() == {}
    assert settings.load(refresh=True, quiet=True).get("backends.environments") == {}

    # The user reads the file and approves the project; then the same command works.
    assert main(["config", "trust"]) == 0
    assert main(["env", "create", "demo", "--tool", "uv", "--register-as", "rocm"]) == 0
    assert set(settings.load(refresh=True, quiet=True).get("backends.environments")) == {
        "cpu",
        "rocm",
    }


# --- tt env list, check, remove ---------------------------------------------------------


def test_an_empty_list_says_how_to_start(work, capsys):
    assert main(["env", "list"]) == 0
    assert "tt env create NAME --tool TOOL" in capsys.readouterr().out
    assert main(["env", "list", "--json"]) == 0
    assert json.loads(capsys.readouterr().out) == {"envs": []}


@pytest.mark.parametrize(
    "created", [1e20, 10**30, 10**400, -1.0], ids=["1e20", "10**30", "10**400", "-1"]
)
def test_a_time_no_date_can_be_made_of_is_listed_as_unknown(work, monkeypatch, capsys, created):
    from datetime import datetime

    class Windows(datetime):
        """Makes no date of a time before 1970, as Windows does: Python raises OSError there."""

        @classmethod
        def fromtimestamp(cls, stamp, tz=None):
            if stamp < 0:
                raise OSError(22, "Invalid argument")
            return super().fromtimestamp(stamp, tz)

    monkeypatch.setattr("training_tracker.launcher.cli.datetime", Windows)
    # The list of environments takes any finite number for a time.
    for name, when in (("demo", created), ("other", 1.0e9)):
        location = str(work / name)
        record = {"tool": "uv", "path": location, "python": "3.12", "torch": "none"}
        entry = registry.entry_for("uv", location, host_platform())
        registry.add(name, {**record, "created": when, "entry": entry})
    assert main(["env", "list"]) == 0
    rows = {line.split()[0]: line.split() for line in capsys.readouterr().out.splitlines()[2:]}
    # NAME, TOOL, KIND, PYTHON, TORCH, BACKENDS, EXISTS, then CREATED.
    assert rows["demo"][7] == "-" and rows["other"][7] != "-"


def test_remove_forgets_and_delete_is_guarded(work, store, capsys):
    assert main(["env", "create", "demo", "--tool", "uv", "--register-as", "cpu"]) == 0
    location = Path(os.path.realpath(store)) / "envs" / "demo"
    (location / ".tt-env.json").unlink()
    capsys.readouterr()

    message = refusal(["env", "remove", "demo", "--delete"])
    assert message.startswith("tt env remove: ") and "has no .tt-env.json" in message
    assert location.is_dir() and list(registry.read()) == ["demo"]
    assert envspec.for_backend("cpu") is not None

    assert main(["env", "remove", "cpu"]) == 0  # by the backend that uses it
    out = capsys.readouterr().out.splitlines()
    assert out == [
        "cpu is the environment demo.",
        "Forgot the environment demo.",
        "Removed the setting backends.environments.cpu (global).",
    ]
    assert location.is_dir(), "without --delete the directory stays"
    assert registry.read() == {} and envspec.for_backend("cpu") is None
    assert refusal(["env", "remove", "demo"]) == (
        "tt env remove: no environment or backend is called demo"
    )
    assert refusal(["env", "check", "demo"]) == (
        "tt env check: no environment or backend is called demo"
    )


def test_delete_removes_what_create_made(work, store, capsys):
    assert main(["env", "create", "demo", "--tool", "uv"]) == 0
    location = Path(os.path.realpath(store)) / "envs" / "demo"
    capsys.readouterr()
    assert main(["env", "remove", "demo", "--delete"]) == 0
    assert capsys.readouterr().out.splitlines() == [
        "Forgot the environment demo.",
        _tilde(f"Deleted {location}"),
        # The files of an environment are often links into the tool's cache.
        "Its packages may still take space in the cache they were installed from; "
        "`uv cache clean` empties that cache.",
    ]
    assert not location.exists() and location.parent.is_dir()


def test_remove_dry_run_reports_without_changing_anything(work, store, capsys):
    from training_tracker.store import gc

    assert main(["env", "create", "demo", "--tool", "uv", "--register-as", "cpu"]) == 0
    location = Path(os.path.realpath(store)) / "envs" / "demo"
    (location / "payload.bin").write_bytes(b"x" * 2500)
    expected_bytes = gc.tree_size(location)
    capsys.readouterr()

    assert main(["env", "remove", "cpu", "--dry-run"]) == 0
    assert capsys.readouterr().out.splitlines() == [
        "cpu is the environment demo.",
        "Would forget the environment demo.",
        "Would remove the setting backends.environments.cpu (global).",
    ]
    assert "demo" in registry.read() and envspec.for_backend("cpu") is not None
    assert location.is_dir()

    assert main(["env", "remove", "demo", "--delete", "--dry-run"]) == 0
    out = capsys.readouterr().out.splitlines()
    assert out[0] == "Would forget the environment demo."
    assert out[1] == "Would remove the setting backends.environments.cpu (global)."
    assert out[2] == _tilde(f"Would delete {location}")
    assert f"{expected_bytes} bytes" in out[3]
    assert "`uv cache clean`" in out[4]
    assert "demo" in registry.read() and envspec.for_backend("cpu") is not None
    assert (location / "payload.bin").is_file() and (location / ".tt-env.json").is_file()

    (location / ".tt-env.json").unlink()
    assert "has no .tt-env.json" in refusal(["env", "remove", "demo", "--delete", "--dry-run"])
    assert "demo" in registry.read() and location.is_dir()


def test_remove_pixi_dry_run_reports_deleted_bytes_and_left_files(work, store, capsys):
    project_dir = work / "pixi-proj"
    project_dir.mkdir()
    (project_dir / ".pixi" / "envs" / "default").mkdir(parents=True)
    (project_dir / ".pixi" / "envs" / "default" / "bin.dat").write_bytes(b"p" * 300)
    (project_dir / "pixi.toml").write_text("[project]\n", encoding="utf-8")
    (project_dir / "pixi.lock").write_text("version: 6\n", encoding="utf-8")
    (project_dir / "train.py").write_text("print(1)\n", encoding="utf-8")
    (project_dir / ".tt-env.json").write_text(
        registry.marker_text("pixi", "px", 1.0, ("pixi.toml", "pixi.lock")),
        encoding="utf-8",
    )
    registry.add(
        "px",
        {
            "tool": "pixi",
            "path": str(project_dir),
            "python": "3.12",
            "torch": "none",
            "created": 1.0,
            "entry": registry.entry_for("pixi", str(project_dir), host_platform()),
        },
    )
    expected = 300 + (project_dir / ".tt-env.json").stat().st_size
    capsys.readouterr()

    assert main(["env", "remove", "px", "--delete", "--dry-run"]) == 0
    out = capsys.readouterr().out
    assert "Would forget the environment px." in out
    assert _tilde(f"Would delete {project_dir / '.pixi'}") in out
    assert _tilde(f"Would delete {project_dir / '.tt-env.json'}") in out
    assert f"Would free {expected} bytes." in out
    assert (
        _tilde(f"Would leave {project_dir / 'pixi.toml'}: the directory also holds train.py") in out
    )
    assert "px" in registry.read() and (project_dir / ".pixi").is_dir()


def test_check_reports_an_environment_that_cannot_start(work, capsys):
    assert main(["env", "create", "demo", "--tool", "uv"]) == 0
    capsys.readouterr()
    # The fake uv left a file where the interpreter should be: it cannot be started.
    assert main(["env", "check", "demo"]) == 1
    out = capsys.readouterr().out.splitlines()
    assert out[0] == "demo: not usable"
    assert out[-1].startswith("  problem    ")


# --- tt project new ---------------------------------------------------------------------


def test_project_new_writes_project_files_and_replaces_nothing(work, bin_dir, capsys):
    assert main(["project", "new", "vae", "--dry-run"]) == 0
    lines = capsys.readouterr().out.splitlines()
    assert lines[0] == f"# create the directory {work / 'vae'}"
    assert len(lines) == 5
    for line, name in zip(lines[1:4], ("tt.toml", "train.py", ".gitignore"), strict=True):
        assert line.startswith(f"# write {work / 'vae' / name}: ")
    assert "AGENTS.md" in lines[4]
    assert not (work / "vae").exists(), "a dry run creates nothing"

    assert main(["project", "new", "vae"]) == 0
    assert _tilde(f"Created project vae in {work / 'vae'}") in capsys.readouterr().out
    assert sorted(entry.name for entry in (work / "vae").iterdir()) == [
        ".gitignore",
        "AGENTS.md",
        "train.py",
        "tt.toml",
    ]
    assert tomllib.loads((work / "vae" / "tt.toml").read_text(encoding="utf-8")) == {
        "project": "vae"
    }
    assert "tt.local.toml" in (work / "vae" / ".gitignore").read_text(encoding="utf-8").split()
    assert tool_calls(bin_dir) == [] and registry.read() == {}

    message = refusal(["project", "new", "vae"])
    assert message.startswith("tt project new: ") and "is a project already" in message

    # Into a directory that has files: they are kept, and said to be kept.
    mine = work / "mine"
    mine.mkdir()
    (mine / "train.py").write_text("print('mine')\n", encoding="utf-8")
    assert main(["project", "new", "mine", "--name", "My project"]) == 0
    assert "already has a train.py" in capsys.readouterr().err
    assert (mine / "train.py").read_text(encoding="utf-8") == "print('mine')\n"
    assert tomllib.loads((mine / "tt.toml").read_text(encoding="utf-8")) == {
        "project": "My project"
    }


def test_project_new_can_start_a_repository_and_an_environment(work, bin_dir, capsys):
    arguments = ["project", "new", "my vae", "--git", "--tool", "uv", "--torch", "none"]
    assert main([*arguments, "--with", "einops"]) == 0
    out = capsys.readouterr().out
    project = work / "my vae"
    location = project / ".venv"
    # The line to type next is one a shell reads as it is meant: the path has a space in it.
    flag = f'"venv:{location}"' if sys.platform == "win32" else f"'venv:{location}'"
    assert _tilde(f"  use it     tt run -e {flag} -- python train.py") in out
    inside = registry.interpreter_in("uv", str(location), host_platform())
    assert tool_calls(bin_dir) == [
        ["init", str(project)],
        ["venv", str(location), "--python", "3.12"],
        ["pip", "install", "--python", inside, "einops"],
    ]
    assert tomllib.loads((project / "tt.toml").read_text(encoding="utf-8")) == {"project": "my vae"}
    # The environment is called after the project, in a form a name allows.
    assert list(registry.read()) == ["my-vae"]
    assert registry.read()["my-vae"]["path"] == str(location)
    assert registry.read_marker(location)["name"] == "my-vae"

    assert main(["project", "new", "second", "--tool", "uv", "--env-name", "chosen"]) == 0
    assert set(registry.read()) == {"my-vae", "chosen"}


def test_project_new_inside_a_repository_asks_git_before_the_project_is_there(
    work, bin_dir, monkeypatch
):
    """The new project's directory is not there yet when git is asked about its file."""
    if sys.platform == "win32":
        # The tracker starts only an `.exe` as git there, and the stand-in is a batch file:
        # it is handed over as the program that was found.
        from training_tracker import _util

        found = _util.program_on_path
        stand_in = str(bin_dir / "git.cmd")
        monkeypatch.setattr(
            _util, "program_on_path", lambda name: stand_in if name == "git" else found(name)
        )
    (work / ".git").mkdir()
    settings._TRACKED.clear()
    assert main(["project", "new", "vae", "--tool", "uv", "--register-as", "cpu"]) == 0
    local = tomllib.loads((work / "vae" / "tt.local.toml").read_text(encoding="utf-8"))
    assert local == {"backends": {"environments": {"cpu": {"venv": str(work / "vae" / ".venv")}}}}
    # Git was asked from the directory that was there, about the path from it.
    asked = [call for call in calls(bin_dir) if "ls-files" in call]
    assert asked and asked[0][-1].endswith(")vae/tt.local.toml")


def test_project_new_registers_the_environment_in_the_new_project(work, monkeypatch, capsys):
    """Not in the directory the command was typed in: that is not the project."""
    arguments = ["project", "new", "vae", "--tool", "uv", "--register-as", "cpu"]
    assert main([*arguments, "--local"]) == 0
    out = capsys.readouterr().out
    new = work / "vae"
    assert sorted(entry.name for entry in work.iterdir()) == ["vae"], "nothing beside the project"
    local = tomllib.loads((new / "tt.local.toml").read_text(encoding="utf-8"))
    assert local == {"backends": {"environments": {"cpu": {"venv": str(new / ".venv")}}}}
    # The file this command created is approved, and no other directory is.
    assert settings.is_trusted(new) and not settings.is_trusted(work)
    assert not settings.global_config_path().exists()

    # Without --local it is the same: the environment is the new project's own.
    assert main(["project", "new", "second", "--tool", "uv", "--register-as", "cuda"]) == 0
    second = tomllib.loads((work / "second" / "tt.local.toml").read_text(encoding="utf-8"))
    assert second["backends"]["environments"] == {"cuda": {"venv": str(work / "second" / ".venv")}}
    # --global is the machine's own file, as everywhere.
    arguments = ["project", "new", "third", "--tool", "uv", "--register-as", "rocm", "--global"]
    assert main(arguments) == 0
    assert not (work / "third" / "tt.local.toml").exists()
    stored = tomllib.loads(settings.global_config_path().read_text(encoding="utf-8"))
    assert stored["backends"]["environments"] == {"rocm": {"venv": str(work / "third" / ".venv")}}
    assert sorted(entry.name for entry in work.iterdir()) == ["second", "third", "vae"]

    # What the summary says to type works in the new project: the backend has its environment.
    assert "tt run --backend cpu -- python train.py" in out
    monkeypatch.setenv("TT_PROJECT_DIR", str(new))
    monkeypatch.chdir(new)
    settings._forget()
    assert envspec.for_backend("cpu").path == str(new / ".venv")
    assert envspec.for_backend("cuda") is None, "another project's environment is not this one's"


def test_project_new_typed_inside_a_project_leaves_that_project_alone(project, tmp_path, capsys):
    assert main(["project", "new", "../other", "--tool", "uv", "--register-as", "cpu"]) == 0
    other = project.parent / "other"
    assert sorted(entry.name for entry in project.iterdir()) == ["tt.toml"]
    assert not settings.is_trusted(project) and settings.is_trusted(other)
    local = tomllib.loads((other / "tt.local.toml").read_text(encoding="utf-8"))
    assert local == {"backends": {"environments": {"cpu": {"venv": str(other / ".venv")}}}}
    assert not settings.global_config_path().exists()

    # A local file that is already in the directory may have arrived with it: never approved
    # on the way, and refused before anything is created.
    arrived = project.parent / "arrived"
    arrived.mkdir()
    (arrived / "tt.local.toml").write_text('store = "elsewhere"\n', encoding="utf-8")
    message = refusal(["project", "new", "../arrived", "--tool", "uv", "--register-as", "cpu"])
    assert "has not been approved" in message
    assert not settings.is_trusted(arrived)
    assert sorted(entry.name for entry in arrived.iterdir()) == ["tt.local.toml"]


def test_environment_options_need_a_tool(work, bin_dir):
    for arguments in (["--python", "3.12"], ["--torch", "cpu"], ["--with", "numpy"]):
        message = refusal(["project", "new", "vae", *arguments])
        assert message == (
            f"tt project new: {arguments[0]} describe an environment; give --tool as well"
        )
    assert "--env-name" in refusal(["project", "new", "vae", "--env-name", "x"])
    assert "git is not installed" in refusal_without_git(["project", "new", "vae", "--git"])
    assert not (work / "vae").exists()


def refusal_without_git(arguments: list[str]) -> str:
    previous = os.environ["PATH"]
    os.environ["PATH"] = ""
    try:
        return refusal(arguments)
    finally:
        os.environ["PATH"] = previous


# --- the command a read-only dashboard offers to copy -----------------------------------


def test_the_command_the_dashboard_offers_asks_for_the_same_thing_inside_a_project(
    project, tmp_path, capsys
):
    """A request from the dashboard says where the environment goes and registers globally.

    Typed inside a project, `tt env create` would by default put the environment
    into the project and the setting into its tt.local.toml. So the command to
    copy has to say both things itself: its dry run is the dashboard's plan.
    """
    root = Path(os.path.realpath(tmp_path)) / "ml"
    root.mkdir()
    settings.set_value(settings.global_config_path(), "projects.roots", [str(root)])
    machine = envs.this_machine()
    assert machine.project_root == project
    asked = {"name": "demo", "tool": "uv", "python": "3.12", "torch": "none"}
    for where in (
        {"root": "store", "path": "", "register_as": "cpu"},
        {"root": "store", "path": ""},
        {"root": "0", "path": "work/env", "register_as": "cpu", "packages": ["einops"]},
        {"root": "0", "path": "vae", "project": {"name": "my vae"}, "register_as": "cuda"},
    ):
        request, problems = envs.validate_request({**asked, **where}, machine, dashboard=True)
        assert problems == [], problems
        steps = envs.plan(request, machine.tools)
        command = envs.equivalent_command(request)
        assert command[0] == "tt"
        assert main([*command[1:], "--dry-run"]) == 0
        printed = capsys.readouterr().out.splitlines()
        assert printed == [envs.describe(step, request.platform) for step in steps], command
    assert sorted(entry.name for entry in project.iterdir()) == ["tt.toml"]


def test_in_store_puts_the_environment_into_the_store_also_inside_a_project(project, store):
    assert main(["env", "create", "demo", "--tool", "uv", "--in-store"]) == 0
    location = Path(os.path.realpath(store)) / "envs" / "demo"
    assert registry.read()["demo"]["path"] == str(location)
    assert (location / "pyvenv.cfg").is_file() and not (project / ".venv").exists()
    # It is another way of saying where, so it does not go together with --path.
    with pytest.raises(SystemExit) as stopped:
        main(["env", "create", "two", "--tool", "uv", "--in-store", "--path", "x"])
    assert stopped.value.code == 2


# --- end to end -------------------------------------------------------------------------


def test_a_real_environment_through_the_command_line(work, capsys):
    """venv is part of Python, so this runs everywhere. No package is installed."""
    arguments = ["env", "create", "real", "--tool", "venv", "--path", "env"]
    assert main([*arguments, "--register-as", "cpu"]) == 0
    capsys.readouterr()
    location = work / "env"
    assert envspec.venv_python(str(location)).is_file()
    assert registry.read()["real"]["python"] == own_python()

    assert main(["env", "check", "real"]) == 0
    out = capsys.readouterr().out.splitlines()
    assert out[0] == "real: ok"
    assert out[1].split() == ["python", platform.python_version()]
    assert out[2].split() == ["torch", "not", "installed"]
    assert out[-1].split() == ["tracker", "can", "be", "imported"]
    assert main(["env", "check", "cpu"]) == 0

    # The same request again is refused before anything runs.
    message = refusal(arguments)
    assert "already exists" in message and "recorded already" in message

    capsys.readouterr()
    assert main(["env", "remove", "real", "--delete"]) == 0
    out = capsys.readouterr().out
    assert _tilde(f"Deleted {location}") in out
    assert "Removed the setting backends.environments.cpu (global)." in out
    assert not location.exists() and work.is_dir()
    assert registry.read() == {} and envspec.for_backend("cpu") is None
    assert sys.executable  # the interpreter that built it is untouched
