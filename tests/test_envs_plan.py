"""The plan for creating an environment: exact argument lists, for every tool and platform.

`plan` is pure, so none of this needs a tool to be installed, and the platform
is passed in: the Windows commands are checked on Linux and the other way round.
"""

from __future__ import annotations

import builtins
import json
import os
import shlex
import subprocess
import sys
import tomllib

import pytest
from envs_support import CREATED, LOCATIONS, REGISTRIES, commands, make_request, tools_for

from training_tracker import settings
from training_tracker.envs import (
    PRESETS,
    Project,
    Registration,
    Step,
    Tool,
    describe,
    equivalent_command,
    paste_text,
    plan,
    presets_for,
    project_steps,
    scaffold,
    step_dict,
)
from training_tracker.envs.presets import find, hardware_warning

CPU_INDEX = "https://download.pytorch.org/whl/cpu"
CUDA_INDEX = "https://download.pytorch.org/whl/cu132"
ROCM_INDEX = "https://download.pytorch.org/whl/rocm10.0"
TORCH = ["torch", "torchvision"]

# --- the command that creates the environment -------------------------------------------

CREATE = {
    ("linux", "venv"): [["/usr/bin/python3.12", "-P", "-m", "venv", "/home/you/envs/demo"]],
    ("linux", "uv"): [["/opt/bin/uv", "venv", "/home/you/envs/demo", "--python", "3.12"]],
    ("linux", "pixi"): [
        ["/opt/bin/pixi", "init", "/home/you/envs/demo"],
        [
            "/opt/bin/pixi",
            "add",
            "--manifest-path",
            "/home/you/envs/demo/pixi.toml",
            "python=3.12.*",
        ],
    ],
    ("linux", "conda"): [
        [
            "/opt/conda/bin/conda",
            "create",
            "--yes",
            "--prefix",
            "/home/you/envs/demo",
            "python=3.12",
            "pip",
        ]
    ],
    ("linux", "mamba"): [
        [
            "/opt/conda/bin/mamba",
            "create",
            "--yes",
            "--prefix",
            "/home/you/envs/demo",
            "python=3.12",
            "pip",
        ]
    ],
    ("darwin", "venv"): [["/usr/bin/python3.12", "-P", "-m", "venv", "/Users/you/envs/demo"]],
    ("darwin", "uv"): [["/opt/bin/uv", "venv", "/Users/you/envs/demo", "--python", "3.12"]],
    ("darwin", "pixi"): [
        ["/opt/bin/pixi", "init", "/Users/you/envs/demo"],
        [
            "/opt/bin/pixi",
            "add",
            "--manifest-path",
            "/Users/you/envs/demo/pixi.toml",
            "python=3.12.*",
        ],
    ],
    ("darwin", "conda"): [
        [
            "/opt/conda/bin/conda",
            "create",
            "--yes",
            "--prefix",
            "/Users/you/envs/demo",
            "python=3.12",
            "pip",
        ]
    ],
    ("darwin", "mamba"): [
        [
            "/opt/conda/bin/mamba",
            "create",
            "--yes",
            "--prefix",
            "/Users/you/envs/demo",
            "python=3.12",
            "pip",
        ]
    ],
    ("win32", "venv"): [["C:\\Python312\\python.exe", "-P", "-m", "venv", "D:\\ml\\envs\\demo"]],
    ("win32", "uv"): [["C:\\tools\\uv.exe", "venv", "D:\\ml\\envs\\demo", "--python", "3.12"]],
    ("win32", "pixi"): [
        ["C:\\tools\\pixi.exe", "init", "D:\\ml\\envs\\demo"],
        [
            "C:\\tools\\pixi.exe",
            "add",
            "--manifest-path",
            "D:\\ml\\envs\\demo\\pixi.toml",
            "python=3.12.*",
        ],
    ],
    ("win32", "conda"): [
        [
            "C:\\conda\\Scripts\\conda.exe",
            "create",
            "--yes",
            "--prefix",
            "D:\\ml\\envs\\demo",
            "python=3.12",
            "pip",
        ]
    ],
    ("win32", "mamba"): [
        [
            "C:\\conda\\Scripts\\mamba.exe",
            "create",
            "--yes",
            "--prefix",
            "D:\\ml\\envs\\demo",
            "python=3.12",
            "pip",
        ]
    ],
}


@pytest.mark.parametrize("platform, tool", sorted(CREATE))
def test_each_tool_creates_the_environment_with_this_command(platform, tool):
    steps = plan(make_request(tool, platform=platform), tools_for(platform))
    assert commands(steps) == CREATE[platform, tool]


# --- the command that installs a PyTorch build ------------------------------------------

# What comes before the packages, for each tool. The interpreter of a virtual
# environment is under Scripts on Windows and bin elsewhere; a conda prefix
# keeps it at the top on Windows.
INSTALL = {
    ("linux", "venv"): ["/home/you/envs/demo/bin/python", "-P", "-m", "pip", "install"],
    ("linux", "uv"): [
        "/opt/bin/uv",
        "pip",
        "install",
        "--python",
        "/home/you/envs/demo/bin/python",
    ],
    ("linux", "pixi"): [
        "/opt/bin/pixi",
        "add",
        "--manifest-path",
        "/home/you/envs/demo/pixi.toml",
        "--pypi",
    ],
    ("linux", "conda"): ["/home/you/envs/demo/bin/python", "-P", "-m", "pip", "install"],
    ("linux", "mamba"): ["/home/you/envs/demo/bin/python", "-P", "-m", "pip", "install"],
    ("darwin", "venv"): ["/Users/you/envs/demo/bin/python", "-P", "-m", "pip", "install"],
    ("darwin", "uv"): [
        "/opt/bin/uv",
        "pip",
        "install",
        "--python",
        "/Users/you/envs/demo/bin/python",
    ],
    ("darwin", "pixi"): [
        "/opt/bin/pixi",
        "add",
        "--manifest-path",
        "/Users/you/envs/demo/pixi.toml",
        "--pypi",
    ],
    ("darwin", "conda"): ["/Users/you/envs/demo/bin/python", "-P", "-m", "pip", "install"],
    ("darwin", "mamba"): ["/Users/you/envs/demo/bin/python", "-P", "-m", "pip", "install"],
    ("win32", "venv"): ["D:\\ml\\envs\\demo\\Scripts\\python.exe", "-P", "-m", "pip", "install"],
    ("win32", "uv"): [
        "C:\\tools\\uv.exe",
        "pip",
        "install",
        "--python",
        "D:\\ml\\envs\\demo\\Scripts\\python.exe",
    ],
    ("win32", "pixi"): [
        "C:\\tools\\pixi.exe",
        "add",
        "--manifest-path",
        "D:\\ml\\envs\\demo\\pixi.toml",
        "--pypi",
    ],
    ("win32", "conda"): ["D:\\ml\\envs\\demo\\python.exe", "-P", "-m", "pip", "install"],
    ("win32", "mamba"): ["D:\\ml\\envs\\demo\\python.exe", "-P", "-m", "pip", "install"],
}
# How each tool is told to use another package index.
INDEX_OPTION = {
    "venv": "--index-url",
    "uv": "--default-index",
    "pixi": "--index",
    "conda": "--index-url",
    "mamba": "--index-url",
}
# The install line of each preset on each platform: the packages and the index.
PRESET = {
    ("linux", "cpu"): (TORCH, CPU_INDEX),
    ("linux", "cuda"): (TORCH, None),
    ("linux", "rocm"): (TORCH, ROCM_INDEX),
    ("darwin", "cpu"): (TORCH, None),
    ("win32", "cpu"): (TORCH, None),
    ("win32", "cuda"): (TORCH, CUDA_INDEX),
    ("win32", "directml"): (["torch-directml"], None),
}
INSTALL_CASES = [
    (platform, preset, tool)
    for platform, preset in sorted(PRESET)
    for tool in ("venv", "uv", "pixi", "conda", "mamba")
]


@pytest.mark.parametrize("platform, preset, tool", INSTALL_CASES)
def test_each_preset_is_installed_with_this_command(platform, preset, tool):
    packages, index = PRESET[platform, preset]
    expected = INSTALL[platform, tool] + ([INDEX_OPTION[tool], index] if index else []) + packages

    steps = plan(make_request(tool, preset, platform), tools_for(platform))

    assert commands(steps) == [*CREATE[platform, tool], expected]
    assert [step.label for step in steps if step.kind == "run"][-1] == "Install PyTorch"


def test_some_whole_commands_written_out():
    """The tables above are put together by the test; these are not."""
    assert commands(plan(make_request("uv", "cpu", "linux"), tools_for("linux")))[-1] == [
        "/opt/bin/uv",
        "pip",
        "install",
        "--python",
        "/home/you/envs/demo/bin/python",
        "--default-index",
        "https://download.pytorch.org/whl/cpu",
        "torch",
        "torchvision",
    ]
    assert commands(plan(make_request("venv", "cuda", "win32"), tools_for("win32")))[-1] == [
        "D:\\ml\\envs\\demo\\Scripts\\python.exe",
        "-P",
        "-m",
        "pip",
        "install",
        "--index-url",
        "https://download.pytorch.org/whl/cu132",
        "torch",
        "torchvision",
    ]
    assert commands(plan(make_request("pixi", "rocm", "linux"), tools_for("linux")))[-1] == [
        "/opt/bin/pixi",
        "add",
        "--manifest-path",
        "/home/you/envs/demo/pixi.toml",
        "--pypi",
        "--index",
        "https://download.pytorch.org/whl/rocm10.0",
        "torch",
        "torchvision",
    ]
    assert commands(plan(make_request("conda", "directml", "win32"), tools_for("win32")))[-1] == [
        "D:\\ml\\envs\\demo\\python.exe",
        "-P",
        "-m",
        "pip",
        "install",
        "torch-directml",
    ]


@pytest.mark.parametrize(
    "platform, preset, reason",
    [
        ("darwin", "rocm", "Linux and Windows only"),
        ("darwin", "cuda", "Linux and Windows only"),
        ("linux", "directml", "Windows only"),
        ("darwin", "directml", "Windows only"),
    ],
)
def test_a_preset_that_does_not_apply_to_the_platform_is_never_planned(platform, preset, reason):
    for tool in ("venv", "uv", "pixi", "conda", "mamba"):
        with pytest.raises(ValueError, match=reason):
            plan(make_request(tool, preset, platform), tools_for(platform))


# --- extra packages and another index ---------------------------------------------------


def test_extra_packages_are_installed_after_pytorch_and_from_the_default_index():
    request = make_request("venv", "cpu", "linux", packages=("einops", "numpy>=2"))
    steps = plan(request, tools_for("linux"))
    python = "/home/you/envs/demo/bin/python"
    assert commands(steps)[1:] == [
        [python, "-P", "-m", "pip", "install", "--index-url", CPU_INDEX, "torch", "torchvision"],
        [python, "-P", "-m", "pip", "install", "einops", "numpy>=2"],
    ]
    assert [step.label for step in steps if step.kind == "run"] == [
        "Create the environment",
        "Install PyTorch",
        "Install the extra packages",
    ]


@pytest.mark.parametrize("tool", ["uv", "pixi", "conda"])
def test_extra_packages_alone(tool):
    request = make_request(tool, "none", "win32", packages=("einops",))
    last = commands(plan(request, tools_for("win32")))[-1]
    assert last == [*INSTALL["win32", tool], "einops"]


def test_an_index_from_the_command_line_takes_the_place_of_the_presets():
    mirror = "https://download.pytorch.org/whl/cu134"
    request = make_request("uv", "cuda", "win32", index_url=mirror, packages=("einops",))
    assert commands(plan(request, tools_for("win32")))[1:] == [
        [*INSTALL["win32", "uv"], "--default-index", mirror, "torch", "torchvision"],
        [*INSTALL["win32", "uv"], "einops"],
    ]


def test_without_a_preset_the_index_is_where_the_extra_packages_come_from():
    mirror = "https://packages.example.org/simple"
    request = make_request("venv", "none", "linux", index_url=mirror, packages=("einops",))
    assert commands(plan(request, tools_for("linux")))[-1] == [
        "/home/you/envs/demo/bin/python",
        "-P",
        "-m",
        "pip",
        "install",
        "--index-url",
        mirror,
        "einops",
    ]


# --- where a tool's options differ by version -------------------------------------------


@pytest.mark.parametrize(
    "version, option",
    [
        ("0.13.6", "--default-index"),
        ("0.4.23", "--default-index"),
        ("0.4.22", "--index-url"),
        ("0.1.0", "--index-url"),
        (None, "--index-url"),
    ],
)
def test_uv_is_given_the_index_option_its_version_has(version, option):
    tools = {**tools_for("linux"), "uv": Tool("uv", "/opt/bin/uv", version)}
    last = commands(plan(make_request("uv", "cpu", "linux"), tools))[-1]
    assert last[5:7] == [option, CPU_INDEX]


@pytest.mark.parametrize("version", ["0.70.0", "0.39.5", None])
def test_a_pixi_that_cannot_take_an_index_is_refused_plainly(version):
    tools = {**tools_for("linux"), "pixi": Tool("pixi", "/opt/bin/pixi", version)}
    with pytest.raises(ValueError, match=r"pixi .*0\.70\.1"):
        plan(make_request("pixi", "cpu", "linux"), tools)
    # Without an index the same pixi is fine.
    assert commands(plan(make_request("pixi", "cuda", "linux"), tools))[-1][-3:] == [
        "--pypi",
        *TORCH,
    ]


def marker_of(steps) -> dict:
    """What the plan writes into the environment's marker file."""
    (step,) = [step for step in steps if step.path and step.path.endswith(".tt-env.json")]
    return json.loads(step.text)


def test_pixi_does_not_create_a_manifest_that_is_already_there():
    request = make_request("pixi", "none", "linux", has_manifest=True)
    steps = plan(request, tools_for("linux"))
    assert commands(steps) == CREATE["linux", "pixi"][1:]
    assert "created_files" not in marker_of(steps), "a manifest that was there is the user's"


def test_venv_uses_the_interpreter_that_was_found_for_the_version():
    request = make_request("venv", "none", "linux", python="3.11", interpreter="/opt/py/python3.11")
    assert commands(plan(request, tools_for("linux"))) == [
        ["/opt/py/python3.11", "-P", "-m", "venv", "/home/you/envs/demo"]
    ]


def test_python_keeps_the_working_directory_off_its_search_path_where_it_can():
    """`-P` is known from Python 3.11. An older interpreter is given the command without it."""
    request = make_request("venv", "none", "linux", python="3.10", interpreter="/opt/py/python3.10")
    assert commands(plan(request, tools_for("linux"))) == [
        ["/opt/py/python3.10", "-m", "venv", "/home/you/envs/demo"]
    ]
    request = make_request("conda", "none", "win32", python="3.9", packages=("einops",))
    assert commands(plan(request, tools_for("win32")))[-1] == [
        "D:\\ml\\envs\\demo\\python.exe",
        "-m",
        "pip",
        "install",
        "einops",
    ]


def test_a_tool_that_is_not_installed_cannot_be_planned():
    tools = {**tools_for("linux"), "conda": Tool("conda", None, None)}
    with pytest.raises(ValueError, match="conda is not installed"):
        plan(make_request("conda"), tools)


# --- everything else a plan does --------------------------------------------------------


def test_the_whole_plan_in_order():
    request = make_request(
        "uv",
        "cpu",
        "win32",
        packages=("einops",),
        register=Registration("cpu", "global", "C:\\Users\\you\\cfg\\config.toml"),
    )
    steps = plan(request, tools_for("win32"))
    assert [(step.kind, step.label) for step in steps] == [
        ("mkdir", "Create the directory the environment goes into"),
        ("run", "Create the environment"),
        ("write", "Mark the directory as created by the tracker"),
        ("write", "Record the environment in the tracker's list"),
        ("run", "Install PyTorch"),
        ("run", "Install the extra packages"),
        (
            "write",
            "Use the environment for backend cpu: set backends.environments.cpu in "
            "config.toml (global)",
        ),
    ]
    mkdir, create, marker, record, _, _, registration = steps
    assert mkdir.path == "D:\\ml\\envs"
    # No command is told where to start: the runner starts each in an empty directory.
    assert {step.cwd for step in steps} == {None}
    assert create.argv[0] == "C:\\tools\\uv.exe"

    assert marker.path == "D:\\ml\\envs\\demo\\.tt-env.json"
    assert json.loads(marker.text) == {
        "created_by": "training-tracker",
        "tool": "uv",
        "name": "demo",
        "created": CREATED,
    }
    assert record.path == REGISTRIES["win32"]
    assert json.loads(record.text) == {
        "demo": {
            "tool": "uv",
            "path": "D:\\ml\\envs\\demo",
            "python": "3.12",
            "torch": "cpu",
            "created": CREATED,
            "entry": {"venv": "D:\\ml\\envs\\demo"},
        }
    }
    assert registration.path == "C:\\Users\\you\\cfg\\config.toml"
    assert tomllib.loads(registration.text) == {
        "backends": {"environments": {"cpu": {"venv": "D:\\ml\\envs\\demo"}}}
    }


@pytest.mark.parametrize(
    "tool, platform, entry",
    [
        ("venv", "linux", {"venv": "/home/you/envs/demo"}),
        ("uv", "win32", {"venv": "D:\\ml\\envs\\demo"}),
        ("pixi", "linux", {"pixi": "default", "manifest": "/home/you/envs/demo/pixi.toml"}),
        ("pixi", "win32", {"pixi": "default", "manifest": "D:\\ml\\envs\\demo\\pixi.toml"}),
        ("conda", "linux", {"python": "/home/you/envs/demo/bin/python"}),
        ("mamba", "win32", {"python": "D:\\ml\\envs\\demo\\python.exe"}),
    ],
)
def test_what_the_settings_record_for_each_tool(tool, platform, entry):
    request = make_request(tool, platform=platform, register=Registration("x", "global", "f.toml"))
    steps = plan(request, tools_for(platform))
    record = json.loads(next(step.text for step in steps if step.path == REGISTRIES[platform]))
    assert record["demo"]["entry"] == entry
    assert tomllib.loads(steps[-1].text)["backends"]["environments"]["x"] == entry
    # What is recorded is a shape the settings accept as an environment.
    assert settings.validate_value("backends.environments.x", entry)[1] is None


def test_the_marker_and_the_record_come_before_anything_is_installed():
    """So that an environment whose installation failed can still be removed by the tracker."""
    for tool in ("venv", "uv", "pixi", "conda", "mamba"):
        steps = plan(make_request(tool, "cpu", "linux", packages=("einops",)), tools_for("linux"))
        labels = [step.label for step in steps]
        assert labels.index("Mark the directory as created by the tracker") < labels.index(
            "Install PyTorch"
        )
        assert labels.index("Record the environment in the tracker's list") < labels.index(
            "Install PyTorch"
        )
        assert steps[-1].label == "Install the extra packages"


def test_the_pixi_marker_names_the_files_the_tracker_created():
    marker = marker_of(plan(make_request("pixi", "none", "linux"), tools_for("linux")))
    assert marker["created_files"] == ["pixi.toml", "pixi.lock"]
    assert marker["tool"] == "pixi" and marker["name"] == "demo"
    for tool in ("venv", "uv", "conda", "mamba"):
        assert "created_files" not in marker_of(plan(make_request(tool), tools_for("linux")))


def test_a_plan_touches_neither_the_disk_nor_a_program(monkeypatch):
    def forbidden(*args, **kwargs):
        raise AssertionError("plan() must not do this")

    with monkeypatch.context() as patch:
        for module, name in (
            (builtins, "open"),
            (os, "stat"),
            (os, "lstat"),
            (os, "listdir"),
            (os, "mkdir"),
            (subprocess, "Popen"),
            (subprocess, "run"),
        ):
            patch.setattr(module, name, forbidden)
        for platform in ("linux", "darwin", "win32"):
            for tool in ("venv", "uv", "pixi", "conda", "mamba"):
                request = make_request(
                    tool,
                    "cpu",
                    platform,
                    packages=("einops",),
                    register=Registration("cpu", "global", "config.toml"),
                    project=Project("demo", LOCATIONS[platform], git="/usr/bin/git"),
                )
                assert plan(request, tools_for(platform))


# --- a project around the environment ---------------------------------------------------


def test_a_project_is_scaffolded_before_its_environment_is_created():
    project = Project("my project", "/home/you/work/demo", git="/usr/bin/git")
    request = make_request(
        "uv", "none", "linux", location="/home/you/work/demo/.venv", project=project
    )
    steps = plan(request, tools_for("linux"))
    assert [(step.kind, step.path or list(step.argv)) for step in steps[:7]] == [
        ("mkdir", "/home/you/work/demo"),
        ("write", "/home/you/work/demo/tt.toml"),
        ("write", "/home/you/work/demo/train.py"),
        ("write", "/home/you/work/demo/.gitignore"),
        ("write", "/home/you/work/demo/AGENTS.md"),
        ("run", ["/usr/bin/git", "init", "/home/you/work/demo"]),
        ("run", ["/opt/bin/uv", "venv", "/home/you/work/demo/.venv", "--python", "3.12"]),
    ]
    # Not in the project either: it may be a directory that arrived from elsewhere.
    assert {step.cwd for step in steps} == {None}
    assert steps[:6] == project_steps(project, "linux")


def test_the_files_of_a_new_project():
    project = Project('the "best" one', "D:\\ml\\best")
    mkdir, toml, train, ignore, agents = project_steps(project, "win32")
    assert mkdir == Step("mkdir", "Create the project directory", path="D:\\ml\\best")
    assert (toml.path, train.path, ignore.path, agents.path) == (
        "D:\\ml\\best\\tt.toml",
        "D:\\ml\\best\\train.py",
        "D:\\ml\\best\\.gitignore",
        "D:\\ml\\best\\AGENTS.md",
    )
    # AGENTS.md: what `tt agent template` prints, with the contract for the person to fill in.
    assert agents.text == scaffold.AGENTS_MD and "Training contract" in agents.text
    # tt.toml: the commented starter file, with only the name set, and valid as a project file.
    data = tomllib.loads(toml.text)
    assert data == {"project": 'the "best" one'}
    assert settings.validate(data, "project") == (data, [])
    assert toml.text.startswith("# Reapoch: settings for this project")
    # train.py: uses the SDK and nothing that is not in the standard library.
    compile(train.text, "train.py", "exec")
    assert "import training_tracker as tt" in train.text
    assert "torch" not in train.text.replace("PyTorch", "")
    # .gitignore: the machine's settings and every place an environment can go.
    lines = ignore.text.splitlines()
    for entry in ("tt.local.toml", ".venv/", ".conda/", ".pixi/", ".tt-env.json"):
        assert entry in lines


def test_files_that_are_already_in_the_project_are_not_written():
    project = Project("demo", "/home/you/demo", skip=("train.py", ".gitignore", "AGENTS.md"))
    steps = project_steps(project, "linux")
    assert [step.path for step in steps] == ["/home/you/demo", "/home/you/demo/tt.toml"]
    assert scaffold.FILES == ("tt.toml", "train.py", ".gitignore", "AGENTS.md")


# --- showing a plan ---------------------------------------------------------------------


def test_a_dry_run_shows_each_command_as_it_would_be_typed():
    request = make_request("uv", "cpu", "win32", packages=("numpy>=2",), location="D:\\my ml\\demo")
    lines = [describe(step, "win32") for step in plan(request, tools_for("win32"))]
    assert lines == [
        "# create the directory D:\\my ml",
        'C:\\tools\\uv.exe venv "D:\\my ml\\demo" --python 3.12',
        "# write D:\\my ml\\demo\\.tt-env.json: Mark the directory as created by the tracker",
        f"# write {REGISTRIES['win32']}: Record the environment in the tracker's list",
        'C:\\tools\\uv.exe pip install --python "D:\\my ml\\demo\\Scripts\\python.exe" '
        "torch torchvision",
        # Typed as it stands, `>` would send the output to a file called `=2`.
        'C:\\tools\\uv.exe pip install --python "D:\\my ml\\demo\\Scripts\\python.exe" "numpy>=2"',
    ]
    request = make_request("venv", "none", "linux", packages=("numpy>=2",))
    assert describe(plan(request, tools_for("linux"))[-1], "linux") == (
        "/home/you/envs/demo/bin/python -P -m pip install 'numpy>=2'"
    )


def test_a_step_is_sent_to_the_dashboard_with_the_tools_bare_name():
    steps = plan(make_request("uv", "cpu", "win32"), tools_for("win32"))
    assert step_dict(steps[1]) == {
        "kind": "run",
        "label": "Create the environment",
        "argv": ["uv", "venv", "D:\\ml\\envs\\demo", "--python", "3.12"],
        "path": None,
    }
    assert step_dict(steps[2]) == {
        "kind": "write",
        "label": "Mark the directory as created by the tracker",
        "argv": [],
        "path": "D:\\ml\\envs\\demo\\.tt-env.json",
    }
    steps = plan(make_request("venv", "cpu", "linux"), tools_for("linux"))
    assert step_dict(steps[1])["argv"][0] == "python3.12"
    assert step_dict(steps[-1])["argv"][:5] == ["python", "-P", "-m", "pip", "install"]


def test_the_command_that_asks_for_the_same_thing():
    """It says where the environment goes and which file is written: see tests/test_env_cli.py."""
    request = make_request(
        "uv",
        "cpu",
        "win32",
        packages=("einops",),
        root="store",
        register=Registration("cpu", "global", "config.toml"),
    )
    assert equivalent_command(request) == [
        "tt",
        "env",
        "create",
        "demo",
        "--tool",
        "uv",
        "--python",
        "3.12",
        "--torch",
        "cpu",
        "--in-store",
        "--with",
        "einops",
        "--register-as",
        "cpu",
        "--global",
    ]
    in_a_root = make_request("pixi", "none", "linux", root="0", path="work/demo")
    assert equivalent_command(in_a_root) == [
        "tt",
        "env",
        "create",
        "demo",
        "--tool",
        "pixi",
        "--python",
        "3.12",
        "--torch",
        "none",
        "--path",
        "/home/you/envs/demo",
    ]
    with_project = make_request(
        "venv",
        "none",
        "linux",
        root="0",
        location="/home/you/work/vae/.venv",
        project=Project("vae", "/home/you/work/vae"),
    )
    assert equivalent_command(with_project) == [
        "tt",
        "project",
        "new",
        "/home/you/work/vae",
        "--name",
        "vae",
        "--env-name",
        "demo",
        "--tool",
        "venv",
        "--python",
        "3.12",
        "--torch",
        "none",
    ]


# --- a command as text to paste into a terminal -----------------------------------------

# Arguments a request can hold that mean something to a shell: version
# specifiers, and directory names that may have arrived from elsewhere.
SPECIFIERS = ["numpy>=2", "torch<3", "name[a,b]>=1,<2", "pkg!=1.0", "pkg==1.*"]
HOSTILE_ANYWHERE = ["a&calc", "b;calc", "c|calc", "(d)", "e f", "g'h", "i^j", "{k}", "#l", "m>n"]
HOSTILE_ON_POSIX = ["c$(calc)", "`calc`", "$HOME", 'say "hi"', "100%", "a\\b", "*", "~"]


def test_a_command_to_paste_is_quoted_wherever_a_shell_would_read_something_into_it():
    """Typed as it stands, `numpy>=2` sends the output to a file called `=2`."""
    argv = ["tt", "env", "create", "demo", "--path", "D:\\ml\\R&D\\b;calc\\.venv", "--global"]
    argv += ["--with", "numpy>=2", "--with", "name[a,b]<3", "--with", "einops"]
    assert paste_text(argv, "win32") == (
        'tt env create demo --path "D:\\ml\\R&D\\b;calc\\.venv" --global '
        '--with "numpy>=2" --with "name[a,b]<3" --with einops'
    )
    # A backslash is quoted too: a bash on Windows would read it as an escape.
    assert paste_text(["tt", "--path", "D:\\ml\\x", "D:\\"], "win32") == (
        'tt --path "D:\\ml\\x" "D:\\\\"'
    )
    assert paste_text(["tt", "--path", "D:\\my ml\\x", "~\\x", ""], "win32") == (
        'tt --path "D:\\my ml\\x" "~\\x" ""'
    )

    argv = ["tt", "env", "create", "demo", "--path", "/home/you/ml/c$(calc)/it's/.venv"]
    argv += ["--with", "numpy>=2", "--with", "einops"]
    assert paste_text(argv, "linux") == (
        "tt env create demo --path '/home/you/ml/c$(calc)/it'\"'\"'s/.venv' "
        "--with 'numpy>=2' --with einops"
    )
    for platform in ("linux", "darwin"):
        for argument in (*SPECIFIERS, *HOSTILE_ANYWHERE, *HOSTILE_ON_POSIX):
            assert shlex.split(paste_text(["tt", argument], platform)) == ["tt", argument]


@pytest.mark.parametrize("argument", ["c$(calc)", "$HOME", "`calc`", "%COMSPEC%", 'a"&calc&"'])
def test_no_text_is_offered_where_the_two_windows_shells_would_read_it_differently(argument):
    """PowerShell expands `$` and a backtick inside double quotes, and cmd.exe expands `%`.

    cmd.exe does not know single quotes, so nothing protects from both.
    """
    assert paste_text(["tt", "env", "create", "demo", "--path", argument], "win32") is None
    assert paste_text(["tt", argument], "linux") is not None


def read_by(shell: list[str], suffix: str, line: str, tmp_path) -> list[str]:
    """The arguments a shell hands to a program when it is given a line to run."""
    script = tmp_path / f"line{suffix}"
    # Windows PowerShell reads a script as UTF-8 only when it starts with a byte order mark.
    script.write_text(line + "\n", encoding="utf-8-sig" if suffix == ".ps1" else "utf-8")
    result = subprocess.run(
        [*shell, str(script)],
        cwd=tmp_path,
        stdin=subprocess.DEVNULL,
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert result.returncode == 0, result.stderr
    return json.loads(result.stdout)


def test_a_shell_reads_the_pasted_text_as_exactly_these_arguments(tmp_path):
    """Run by the real shells: nothing is redirected, nothing more is started."""
    show = tmp_path / "show.py"
    show.write_text("import json, sys\nprint(json.dumps(sys.argv[1:]))\n", encoding="utf-8")
    program = [sys.executable, "-I", str(show)]
    windows = sys.platform == "win32"
    arguments = [*SPECIFIERS, *HOSTILE_ANYWHERE, *([] if windows else HOSTILE_ON_POSIX)]
    arguments += ["--path", str(tmp_path / "R&D" / "b;calc" / ".venv")]
    line = paste_text([*program, *arguments], "win32" if windows else "linux")
    assert line is not None, "the directory of the test holds a character no quoting covers"

    written = ["show.py"]
    if not windows:
        assert read_by(["sh"], ".sh", line, tmp_path) == arguments
        written.append("line.sh")
    else:
        system = os.path.join(os.environ.get("SystemRoot", "C:\\Windows"), "System32")
        cmd = [os.path.join(system, "cmd.exe"), "/d", "/c"]
        assert read_by(cmd, ".cmd", "@" + line, tmp_path) == arguments
        written.append("line.cmd")
        powershell = os.path.join(system, "WindowsPowerShell", "v1.0", "powershell.exe")
        if os.path.isfile(powershell):
            options = ["-NoProfile", "-NonInteractive", "-ExecutionPolicy", "Bypass", "-File"]
            # `&` runs a program whose name is written in quotes, as the interpreter's path is.
            assert read_by([powershell, *options], ".ps1", "& " + line, tmp_path) == arguments
            written.append("line.ps1")
    # No redirection took place: nothing was written but the files of the test.
    assert sorted(entry.name for entry in tmp_path.iterdir()) == sorted(written)


# --- the table of PyTorch builds --------------------------------------------------------


def test_every_preset_is_listed_on_every_platform_with_a_reason_when_it_does_not_apply():
    for platform in ("win32", "linux", "darwin"):
        listed = presets_for(platform)
        assert [preset["name"] for preset in listed] == [
            "none",
            "cpu",
            "cuda",
            "rocm",
            "xpu",
            "directml",
        ]
        for preset in listed:
            assert set(preset) == {
                "name",
                "label",
                "available",
                "reason",
                "note",
                "packages",
                "needs_gpu_target",
            }
            assert preset["available"] is (preset["reason"] is None)
    by_name = {preset["name"]: preset for preset in presets_for("win32")}
    assert by_name["none"] == {
        "name": "none",
        "label": "No PyTorch",
        "available": True,
        "reason": None,
        "note": "",
        "packages": [],
        "needs_gpu_target": False,
    }
    assert by_name["rocm"]["available"] is True and by_name["rocm"]["reason"] is None
    assert by_name["rocm"]["label"] == "PyTorch for AMD ROCm (TheRock)"
    assert by_name["rocm"]["needs_gpu_target"] is True
    assert by_name["rocm"]["packages"] == [
        "torch[device-{gpu_target}]",
        "torchvision[device-{gpu_target}]",
        "torchaudio",
    ]
    assert by_name["cpu"]["label"] == "PyTorch, CPU only"
    assert by_name["directml"]["packages"] == ["torch-directml"]
    available = {
        platform: [p["name"] for p in presets_for(platform) if p["available"]]
        for platform in ("win32", "linux", "darwin")
    }
    assert available == {
        "win32": ["none", "cpu", "cuda", "rocm", "xpu", "directml"],
        "linux": ["none", "cpu", "cuda", "rocm", "xpu"],
        "darwin": ["none", "cpu"],
    }


def test_a_preset_is_unavailable_for_a_python_version_it_has_no_build_for():
    assert find("cpu", "linux", "3.10") == (None, "needs Python 3.11 to 3.15")
    assert find("cpu", "linux", "3.15")[1] is None
    assert find("directml", "win32", "3.13") == (None, "needs Python 3.9 to 3.12")
    assert find("directml", "win32", "3.12")[1] is None
    assert find("none", "linux", "3.9")[1] is None
    assert find("nonsense", "linux")[0] is None
    listed = {preset["name"]: preset for preset in presets_for("win32", "3.13")}
    assert listed["directml"]["available"] is False and listed["cuda"]["available"] is True
    with pytest.raises(ValueError, match="needs Python 3.11 to 3.15"):
        plan(make_request("venv", "cpu", "linux", python="3.10"), tools_for("linux"))


def test_the_table_holds_only_install_lines_by_package_name():
    from training_tracker.envs.validate import PACKAGE

    for preset in PRESETS:
        assert preset.platforms and preset.label
        assert all(
            PACKAGE.fullmatch(package.format(gpu_target="gfx1010")) for package in preset.packages
        )
        if preset.index_url:
            assert (
                preset.index_url.startswith("https://download.pytorch.org/whl/")
                or preset.index_url == "https://stable.repo.amd.com/rocm/whl-next/"
            )
        if preset.name != "none":
            assert preset.packages and preset.pythons and preset.note
    assert len([p for p in PRESETS if p.name == "rocm" and "win32" in p.platforms]) == 1


@pytest.mark.parametrize("tool", ["uv", "venv", "pixi", "conda", "mamba"])
def test_windows_rocm_commands_or_explicit_tool_refusal(tool):
    request = make_request(tool, "rocm", "win32", gpu_target="gfx1010")
    if tool in ("pixi", "conda", "mamba"):
        with pytest.raises(
            ValueError, match=f"Windows ROCm with {tool}.*use --tool uv or --tool venv"
        ):
            plan(request, tools_for("win32"))
        return
    expected = {
        "uv": [
            "C:\\tools\\uv.exe",
            "pip",
            "install",
            "--python",
            "D:\\ml\\envs\\demo\\Scripts\\python.exe",
            "--default-index",
            "https://stable.repo.amd.com/rocm/whl-next/",
            "torch[device-gfx1010]",
            "torchvision[device-gfx1010]",
            "torchaudio",
        ],
        "venv": [
            "D:\\ml\\envs\\demo\\Scripts\\python.exe",
            "-P",
            "-m",
            "pip",
            "install",
            "--index-url",
            "https://stable.repo.amd.com/rocm/whl-next/",
            "torch[device-gfx1010]",
            "torchvision[device-gfx1010]",
            "torchaudio",
        ],
    }
    assert commands(plan(request, tools_for("win32"))) == [*CREATE["win32", tool], expected[tool]]
    command = equivalent_command(request)
    assert command[command.index("--gpu-target") + 1] == "gfx1010"


def test_windows_rocm_old_uv_and_override_keep_the_device_extras():
    tools = tools_for("win32")
    tools["uv"] = Tool("uv", tools["uv"].path, "0.4.22")
    request = make_request(
        "uv",
        "rocm",
        "win32",
        gpu_target="gfx1100",
        index_url="https://nightly.repo.amd.com/rocm/whl-next/",
    )
    assert commands(plan(request, tools))[-1] == [
        *INSTALL["win32", "uv"],
        "--index-url",
        "https://nightly.repo.amd.com/rocm/whl-next/",
        "torch[device-gfx1100]",
        "torchvision[device-gfx1100]",
        "torchaudio",
    ]


@pytest.mark.parametrize("tool", ["uv", "venv", "pixi", "conda", "mamba"])
@pytest.mark.parametrize(
    ("target", "channel"),
    [
        ("gfx1030", "https://stable.repo.amd.com/rocm/whl-next/"),
        # AMD's stable release cannot train on Navi 10 under Linux: the nightly is the default.
        ("gfx1010", "https://nightly.repo.amd.com/rocm/whl-next/"),
    ],
)
def test_linux_rocm_with_a_target_installs_amds_build(tool, target, channel):
    request = make_request(tool, "rocm", "linux", gpu_target=target)
    if tool in ("pixi", "conda", "mamba"):
        with pytest.raises(
            ValueError, match=f"AMD's ROCm build with {tool}.*use --tool uv or --tool venv"
        ):
            plan(request, tools_for("linux"))
        return
    index = "--default-index" if tool == "uv" else "--index-url"
    assert commands(plan(request, tools_for("linux"))) == [
        *CREATE["linux", tool],
        [
            *INSTALL["linux", tool],
            index,
            channel,
            f"torch[device-{target}]",
            f"torchvision[device-{target}]",
            "torchaudio",
        ],
    ]
    command = equivalent_command(request)
    assert command[command.index("--gpu-target") + 1] == target
    # The default is not written into the command: repeating it gives the default again.
    assert "--index-url" not in command


def test_a_named_channel_wins_over_the_nightly_default_for_navi_10():
    stable = "https://stable.repo.amd.com/rocm/whl-next/"
    request = make_request("uv", "rocm", "linux", gpu_target="gfx1010", index_url=stable)
    install = commands(plan(request, tools_for("linux")))[-1]
    assert stable in install and "https://nightly.repo.amd.com/rocm/whl-next/" not in install
    windows = make_request("uv", "rocm", "win32", gpu_target="gfx1010")
    assert stable in commands(plan(windows, tools_for("win32")))[-1]


def test_linux_rocm_without_a_target_is_still_pytorchs_own_build():
    request = make_request("uv", "rocm", "linux")
    assert commands(plan(request, tools_for("linux")))[-1] == [
        *INSTALL["linux", "uv"],
        "--default-index",
        "https://download.pytorch.org/whl/rocm10.0",
        "torch",
        "torchvision",
    ]
    assert find("rocm", "linux")[0].needs_gpu_target is False
    assert find("rocm", "linux", with_target=True)[0].needs_gpu_target is True
    assert find("rocm", "win32")[0].needs_gpu_target is True, "Windows has AMD's build only"
    assert len([p for p in PRESETS if p.name == "rocm" and "linux" in p.platforms]) == 2


@pytest.mark.parametrize("target", [None, "gfx942", "gfx1010];bad", "gfx117x"])
def test_windows_rocm_planner_requires_a_concrete_windows_target(target):
    with pytest.raises(ValueError, match="--gpu-target"):
        plan(make_request("uv", "rocm", "win32", gpu_target=target), tools_for("win32"))


def test_windows_rocm_python_versions_are_from_the_torch_wheels():
    assert find("rocm", "win32")[0].pythons == ("3.10", "3.11", "3.12", "3.13", "3.14")
    for python in ("3.9", "3.15"):
        assert find("rocm", "win32", python) == (None, "needs Python 3.10 to 3.14")


def test_a_build_for_hardware_the_machine_lacks_gets_a_warning_not_a_refusal():
    """The description names one GPU, so the warning says what was seen, not what is there.

    A machine with a second GPU, an integrated one beside an NVIDIA card,
    must not be told as a fact that it has no NVIDIA GPU.
    """
    assert hardware_warning("cuda", "AMD Radeon RX 5700 XT") == (
        "The GPU the tracker recorded for this machine (AMD Radeon RX 5700 XT) is not an "
        "NVIDIA GPU. If the machine has no other, the CUDA build will install but not use one."
    )
    assert hardware_warning("cuda", "0x8086:0x9a49").startswith(
        "The GPU the tracker recorded for this machine (0x8086:0x9a49) is not an NVIDIA GPU."
    )
    assert hardware_warning("cuda", "") == (
        "The tracker recorded no GPU for this machine. Without an NVIDIA GPU the CUDA build "
        "will install but not use one."
    ), "a machine described without a GPU"
    assert hardware_warning("cuda", None) is None, "nothing is claimed about an unknown machine"
    assert hardware_warning("cuda", "NVIDIA GeForce RTX 4070") is None
    assert hardware_warning("cuda", "0x10de:0x2786") is None  # how Linux names it
    assert hardware_warning("rocm", "NVIDIA GeForce RTX 4070").endswith(
        "is not an AMD GPU. If the machine has no other, the ROCm build will install but not "
        "use one."
    )
    assert hardware_warning("rocm", "AMD Radeon RX 5700 XT") is None
    assert hardware_warning("rocm", "0x1002:0x731f") is None
    assert hardware_warning("cpu", None) is None and hardware_warning("directml", None) is None
