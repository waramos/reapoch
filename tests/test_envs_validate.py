"""Every rule a request to create an environment must meet, tried with hostile input.

The same function checks what the command line was given and what a browser
sent; the second is held to more.
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import pytest
from envs_support import host_platform, link, make_machine, own_python, tools_for

from training_tracker import settings
from training_tracker.envs import (
    MAX_PACKAGES,
    Tool,
    inside_root,
    list_directories,
    plan,
    validate_project,
    validate_request,
)
from training_tracker.envs import tools as tools_module
from training_tracker.envs.validate import MAX_DIRECTORIES, PACKAGE

# Text no field may hold: shell syntax, path tricks, control characters.
HOSTILE = [
    "a;b",
    "a&b",
    "a&&b",
    "a|b",
    "a>b",
    "a<b",
    "$(reboot)",
    "`reboot`",
    "a b",
    "a\nb",
    "a\rb",
    "a\tb",
    "a\x00b",
    "a\x1bb",
    "a\u202eb",
    "..",
    "../a",
    "a/b",
    "a\\b",
    "C:a",
    "C:\\a",
    "\\\\server\\share",
    "//server/share",
    "%PATH%",
    "$HOME",
    "~",
    "'a'",
    '"a"',
    "a*",
    "a?",
    "",
    " ",
]


@pytest.fixture
def machine(tmp_path):
    """Every tool installed, as far as validation can tell; venv is the real interpreter."""
    tools = tools_for(host_platform())
    tools["venv"] = Tool("venv", sys.executable, ".".join(map(str, sys.version_info[:3])))
    return make_machine(tmp_path, tools)


def accepted(data, machine, **options):
    request, problems = validate_request(data, machine, **options)
    assert problems == [] and request is not None, problems
    return request


def refused(data, machine, **options) -> list[str]:
    request, problems = validate_request(data, machine, **options)
    assert request is None and problems, "the request should have been refused"
    assert all(isinstance(problem, str) and problem for problem in problems)
    return problems


def one_problem(data, machine, **options) -> str:
    problems = refused(data, machine, **options)
    assert len(problems) == 1, problems
    return problems[0]


# --- a request that is fine -------------------------------------------------------------


@pytest.mark.parametrize("dashboard_request", [False, True])
def test_windows_rocm_explicit_target_and_round_trip(machine, dashboard_request):
    from dataclasses import replace

    there = replace(machine, platform="win32", find_gpu=lambda: None)
    data = {"name": "demo", "tool": "uv", "torch": "rocm", "gpu_target": "gfx1010"}
    if dashboard_request:
        data.update(root="store", path="")
    request = accepted(data, there, dashboard=dashboard_request)
    assert request.gpu_target == "gfx1010"
    assert "Windows ROCm GPU target: gfx1010." in request.warnings
    assert any("stable channel" in note and "recent Radeon" in note for note in request.warnings)
    assert request.as_dict()["gpu_target"] == "gfx1010"
    if dashboard_request:
        assert accepted(request.as_dict(), there, dashboard=True).gpu_target == "gfx1010"


@pytest.mark.parametrize(
    "gpu,target",
    [
        ("AMD Radeon RX 5700 XT", "gfx1010"),
        ("AMD Radeon RX 5700", "gfx1010"),
        ("AMD Radeon RX 7900 XTX", "gfx1100"),
        ("AMD Radeon RX 7900 XT", "gfx1100"),
        ("AMD Radeon RX 9070 XT", "gfx1201"),
        ("AMD Radeon(TM) RX 5700 XT", "gfx1010"),
        ("  amd   radeon rx 5700 xt  ", "gfx1010"),
        ("AMD Instinct MI250X", "gfx90a"),
    ],
)
def test_windows_rocm_recognises_published_names(machine, gpu, target):
    from dataclasses import replace

    there = replace(machine, platform="win32", find_gpu=lambda: gpu)
    request = accepted({"name": "demo", "tool": "uv", "torch": "rocm"}, there)
    assert request.gpu_target == target
    assert f"Recognised GPU {gpu}; selected target {target}." in request.warnings


@pytest.mark.parametrize(
    "gpu", [None, "", "AMD Radeon Graphics", "AMD Radeon RX 5700 XTX", "NVIDIA GeForce RTX 4070"]
)
def test_windows_rocm_unknown_gpu_explains_override(machine, gpu):
    from dataclasses import replace

    there = replace(machine, platform="win32", find_gpu=lambda: gpu)
    problem = one_problem({"name": "demo", "tool": "uv", "torch": "rocm"}, there)
    assert "could not be recognised" in problem and "--gpu-target gfxNNNN" in problem
    assert "RELEASES.md#gfx-target-lookup-table" in problem


@pytest.mark.parametrize("target", [*HOSTILE, "gfx942", "gfx950", "GFX1010", 5, [], {}, True])
def test_windows_rocm_rejects_targets_outside_the_allowlist(machine, target):
    from dataclasses import replace

    there = replace(machine, platform="win32")
    problem = one_problem(
        {"name": "demo", "tool": "uv", "torch": "rocm", "gpu_target": target}, there
    )
    assert "not listed by AMD for Windows" in problem and "--gpu-target" in problem


def test_windows_rocm_unverified_target_warns_but_is_planned(machine):
    from dataclasses import replace

    there = replace(machine, platform="win32")
    request = accepted(
        {"name": "demo", "tool": "uv", "torch": "rocm", "gpu_target": "gfx906"}, there
    )
    assert any(
        "not marked gfx906 Sanity Tested" in note and "may fail at runtime" in note
        for note in request.warnings
    )
    assert "torch[device-gfx906]" in next(
        step.argv for step in plan(request, there.tools) if step.label == "Install PyTorch"
    )


@pytest.mark.parametrize(
    "platform,torch", [("linux", "cuda"), ("win32", "cpu"), ("darwin", "none")]
)
def test_gpu_target_has_no_meaning_for_other_builds(machine, platform, torch):
    from dataclasses import replace

    there = replace(machine, platform=platform)
    problem = one_problem(
        {"name": "demo", "tool": "uv", "torch": torch, "gpu_target": "gfx1010"}, there
    )
    assert problem == "--gpu-target is only used with --torch rocm, on Windows and Linux"


# --- ROCm on Linux: PyTorch's own build, or AMD's when a GPU target is given -------------

# What `lspci` calls the cards: the chip, then the cards built on it.
NAVI_10 = (
    "Advanced Micro Devices, Inc. [AMD/ATI] Navi 10 [Radeon RX 5600 OEM/5600 XT / 5700/5700 XT]"
)
NAVI_31 = (
    "Advanced Micro Devices, Inc. [AMD/ATI] Navi 31 [Radeon RX 7900 XT/7900 XTX/7900 GRE/7900M]"
)


def test_linux_rocm_with_a_target_is_amds_build(machine):
    from dataclasses import replace

    there = replace(machine, platform="linux", find_gpu=lambda: None)
    request = accepted(
        {"name": "demo", "tool": "uv", "torch": "rocm", "gpu_target": "gfx1030"}, there
    )
    assert request.gpu_target == "gfx1030"
    assert "Linux ROCm GPU target: gfx1030." in request.warnings
    assert any("stable channel" in note for note in request.warnings)
    assert not any("nightly" in note for note in request.warnings)
    install = next(s.argv for s in plan(request, there.tools) if s.label == "Install PyTorch")
    assert "torch[device-gfx1030]" in install
    assert "https://stable.repo.amd.com/rocm/whl-next/" in install


STABLE = "https://stable.repo.amd.com/rocm/whl-next/"
NIGHTLY = "https://nightly.repo.amd.com/rocm/whl-next/"


def test_navi_10_on_linux_takes_amds_nightly_build_and_says_why(machine):
    """AMD's stable release installs for gfx1010 and cannot train there."""
    from dataclasses import replace

    def install_of(platform, **extra):
        there = replace(machine, platform=platform, find_gpu=lambda: None)
        data = {"name": "demo", "tool": "uv", "torch": "rocm", "gpu_target": "gfx1010", **extra}
        request = accepted(data, there)
        argv = next(s.argv for s in plan(request, there.tools) if s.label == "Install PyTorch")
        return argv, [note for note in request.warnings if "nightly channel" in note]

    argv, said = install_of("linux")
    assert NIGHTLY in argv and STABLE not in argv and "torch[device-gfx1010]" in argv
    assert len(said) == 1
    assert "Navi 10" in said[0] and "batch normalisation" in said[0]
    assert "tt doctor --smoke" in said[0] and "--index-url" in said[0]
    # A channel that is named is the one used, and nothing is said.
    argv, said = install_of("linux", index_url=STABLE)
    assert STABLE in argv and NIGHTLY not in argv and said == []
    # Nothing is known against the stable release for this card on Windows.
    argv, said = install_of("win32")
    assert STABLE in argv and NIGHTLY not in argv and said == []


@pytest.mark.parametrize(
    "gpu,warned",
    [
        (NAVI_10, "gfx1010"),  # no code for it in PyTorch's own build
        ("AMD Radeon RX 5700 XT", "gfx1010"),
        (NAVI_31, None),  # gfx1100: PyTorch's own build has it
        ("AMD Radeon RX 7900 XTX", None),
        ("NVIDIA Corporation GA104 [GeForce RTX 3070]", None),
        ("AMD Radeon Graphics", None),
        ("", None),
        (None, None),
    ],
)
def test_linux_rocm_without_a_target_says_when_pytorchs_build_cannot_run_the_card(
    machine, gpu, warned
):
    from dataclasses import replace

    there = replace(machine, platform="linux", find_gpu=lambda: gpu)
    request = accepted({"name": "demo", "tool": "uv", "torch": "rocm"}, there)
    assert request.gpu_target is None, "the default on Linux stays PyTorch's own build"
    install = next(s.argv for s in plan(request, there.tools) if s.label == "Install PyTorch")
    assert "https://download.pytorch.org/whl/rocm10.0" in install
    said = [note for note in request.warnings if "has no GPU code for" in note]
    if warned is None:
        assert said == []
    else:
        assert len(said) == 1 and f"Add --gpu-target {warned}" in said[0] and gpu in said[0]


def test_a_gpu_target_is_only_suggested_when_the_listed_cards_agree():
    from training_tracker.envs.gpu_targets import from_pci_name

    assert from_pci_name(NAVI_10) == "gfx1010"
    assert from_pci_name(NAVI_31) == "gfx1100"
    assert from_pci_name("Navi 23 [Radeon RX 6600/6600 XT/6600M]") == "gfx1032"
    # Two published cards on one list with different targets: no suggestion.
    assert from_pci_name("Made up [Radeon RX 5700 XT/7600]") is None
    for unknown in (None, "", "AMD Radeon RX 5700 XT", "Navi 10", "Chip [Something else]"):
        assert from_pci_name(unknown) is None


def test_linux_lists_the_targets_amd_publishes_for_linux(machine):
    from dataclasses import replace

    linux = replace(machine, platform="linux", find_gpu=lambda: None)
    windows = replace(machine, platform="win32", find_gpu=lambda: None)
    for target in ("gfx942", "gfx950"):  # Instinct cards, listed for Linux only
        data = {"name": "demo", "tool": "uv", "torch": "rocm", "gpu_target": target}
        assert accepted(data, linux).gpu_target == target
        assert "not listed by AMD for Windows" in one_problem(data, windows)
    # Sanity Tested on Linux, not on Windows.
    data = {"name": "demo", "tool": "uv", "torch": "rocm", "gpu_target": "gfx90a"}
    assert not any("Sanity Tested" in note for note in accepted(data, linux).warnings)
    assert any("Sanity Tested on Windows" in note for note in accepted(data, windows).warnings)
    data["gpu_target"] = "gfx906"
    assert any("Sanity Tested on Linux" in note for note in accepted(data, linux).warnings)
    for target in ("gfx1250", "gfx117x", "gfx9999", "GFX1010", 5):
        data["gpu_target"] = target
        assert "--gpu-target" in one_problem(data, linux)


def test_the_python_versions_of_linux_rocm_follow_the_build_that_is_chosen(machine):
    from dataclasses import replace

    there = replace(machine, platform="linux", find_gpu=lambda: None)
    amd = {"name": "demo", "tool": "uv", "torch": "rocm", "gpu_target": "gfx1010"}
    own = {"name": "demo", "tool": "uv", "torch": "rocm"}
    assert accepted({**amd, "python": "3.10"}, there).python == "3.10"
    assert "needs Python 3.10 to 3.14" in one_problem({**amd, "python": "3.15"}, there)
    assert accepted({**own, "python": "3.15"}, there).python == "3.15"
    assert "needs Python 3.11 to 3.15" in one_problem({**own, "python": "3.10"}, there)


@pytest.mark.parametrize("tool", ["pixi", "conda", "mamba"])
def test_windows_rocm_unsupported_tools_are_refused_before_running(machine, tool):
    from dataclasses import replace

    there = replace(machine, platform="win32")
    problem = one_problem(
        {"name": "demo", "tool": tool, "torch": "rocm", "gpu_target": "gfx1010"}, there
    )
    assert f"Windows ROCm with {tool}" in problem and "use --tool uv or --tool venv" in problem


def test_windows_gpu_data_covers_the_documented_lookup_rows():
    from training_tracker.envs.gpu_targets import WINDOWS_TARGETS, from_gpu_name

    expected = {
        "gfx1201",
        "gfx1200",
        "gfx1153",
        "gfx1152",
        "gfx1151",
        "gfx1150",
        "gfx1103",
        "gfx1102",
        "gfx1101",
        "gfx1100",
        "gfx1036",
        "gfx1035",
        "gfx1034",
        "gfx1033",
        "gfx1032",
        "gfx1031",
        "gfx1030",
        "gfx1012",
        "gfx1011",
        "gfx1010",
        "gfx906",
        "gfx900",
        "gfx90a",
        "gfx908",
    }
    assert {target for target, _, names in WINDOWS_TARGETS if names} == expected
    for target, _, names in WINDOWS_TARGETS:
        for name in names:
            assert from_gpu_name("AMD " + name) == target


def test_the_smallest_request_gets_the_defaults(machine, tmp_path):
    request = accepted({"name": "demo", "tool": "venv"}, machine, created=5.0)
    assert request.name == "demo" and request.tool == "venv"
    assert request.python == own_python(), "venv builds on the Python that runs tt"
    assert request.interpreter == sys.executable
    assert request.torch == "none" and request.packages == ()
    assert Path(request.location) == Path(os.path.realpath(tmp_path / "store" / "envs" / "demo"))
    assert Path(request.registry) == machine.config_dir / "envs.json"
    assert request.platform == host_platform() and request.created == 5.0
    assert request.register is None and request.project is None and request.warnings == ()
    assert request.root is None and request.path == ""
    # A request that passed can always be planned.
    assert plan(request, machine.tools)


def test_the_other_tools_default_to_python_3_12(machine):
    for tool in ("uv", "pixi", "conda", "mamba"):
        assert accepted({"name": "demo", "tool": tool}, machine).python == "3.12"


def test_a_request_is_a_table_and_nothing_else(machine):
    for data in (None, "demo", ["demo"], 3):
        assert refused(data, machine) == ["a request must be a table of fields"]


def test_unknown_fields_are_refused(machine):
    data = {"name": "demo", "tool": "venv", "shell": True, "argv": ["rm"], "root": "store"}
    problems = refused(data, machine)
    assert problems == ["unknown field 'shell'", "unknown field 'argv'", "unknown field 'root'"]
    # The fields that only the command line has are unknown to the dashboard.
    data = {"name": "demo", "tool": "venv", "root": "store", "target": "local"}
    assert refused(data, machine, dashboard=True) == ["unknown field 'target'"]


def test_every_problem_is_reported_at_once(machine):
    data = {
        "name": "../demo",
        "tool": "pip",
        "python": "2.7",
        "torch": "tensorflow",
        "packages": ["-r requirements.txt", "ok", "https://example.org/x.whl"],
        "index_url": "ftp://example.org",
        "register_as": "a.b",
        "extra": 1,
    }
    problems = refused(data, machine)
    assert len(problems) == 9
    for word in (
        "extra",
        "name",
        "tool",
        "Python",
        "PyTorch",
        "-r req",
        "x.whl",
        "index",
        "backend",
    ):
        assert any(word in problem for problem in problems), word


# --- names ------------------------------------------------------------------------------


@pytest.mark.parametrize("name", ["a", "A1", "demo", "my-env_2.0", "0", "x" * 64])
def test_names_that_are_accepted(machine, name):
    assert accepted({"name": name, "tool": "venv"}, machine).name == name


@pytest.mark.parametrize(
    "name",
    [
        *HOSTILE,
        "-a",
        ".a",
        "_a",
        "a.",
        "x" * 65,
        "con",
        "NUL",
        "com1",
        "LPT9",
        "aux.txt",
        "caf\u00e9",
        None,
        3,
        ["demo"],
        {"name": "demo"},
    ],
)
def test_names_that_are_refused(machine, name):
    problem = one_problem({"name": name, "tool": "venv"}, machine)
    assert problem.startswith("the name")
    assert "\n" not in problem and "\x00" not in problem and "\x1b" not in problem


# --- the tool ---------------------------------------------------------------------------


@pytest.mark.parametrize("tool", [*HOSTILE, "pip", "UV", "uv.exe", "/opt/bin/uv", None, 3, ["uv"]])
def test_the_tool_is_one_of_the_five_by_name(machine, tool):
    assert one_problem({"name": "demo", "tool": tool}, machine).startswith(
        "the tool must be one of"
    )


def test_a_tool_that_is_not_installed_is_named_with_where_to_get_it(machine, tmp_path):
    tools = {**machine.tools, "conda": Tool("conda", None, None)}
    bare = make_machine(tmp_path, tools)
    problem = one_problem({"name": "demo", "tool": "conda"}, bare)
    assert problem == (
        "conda is not installed: it was not found on PATH (see https://docs.conda.io/)"
    )
    # A machine that was never told about a tool does not have it either.
    assert "mamba is not installed" in one_problem(
        {"name": "demo", "tool": "mamba"}, make_machine(tmp_path)
    )


# --- the Python version -----------------------------------------------------------------


@pytest.mark.parametrize("version", ["3.9", "3.10", "3.11", "3.12", "3.15", "3.19"])
def test_python_versions_that_are_accepted(machine, version):
    request, problems = validate_request({"name": "demo", "tool": "uv", "python": version}, machine)
    assert problems == [] and request.python == version


@pytest.mark.parametrize(
    "version",
    [
        *HOSTILE,
        "3",
        "3.8",
        "3.20",
        "3.1",
        "2.7",
        "4.0",
        "3.12.1",
        "3.12 ",
        " 3.12",
        "python3.12",
        ">=3.12",
        "3.12;",
        "3,12",
        3.12,
        312,
        ["3.12"],
    ],
)
def test_python_versions_that_are_refused(machine, version):
    problem = one_problem({"name": "demo", "tool": "uv", "python": version}, machine)
    assert problem.startswith("the Python version must be written like 3.12")


def test_venv_needs_an_interpreter_of_the_version_asked_for(machine, tmp_path):
    other = "3.11" if own_python() != "3.11" else "3.12"
    problem = one_problem({"name": "demo", "tool": "venv", "python": other}, machine)
    assert problem.startswith(f"no Python {other} was found on this machine")
    assert "uv, pixi, conda or mamba" in problem

    found = make_machine(tmp_path, machine.tools, find_python=lambda version: f"/opt/py/{version}")
    request = accepted({"name": "demo", "tool": "venv", "python": other}, found)
    assert request.interpreter == f"/opt/py/{other}"
    assert plan(request, found.tools)[1].argv[:4] == (f"/opt/py/{other}", "-P", "-m", "venv")
    # Asking for the version tt runs on needs no search.
    same = accepted({"name": "demo", "tool": "venv", "python": own_python()}, machine)
    assert same.interpreter == sys.executable


def test_a_python_too_old_for_the_tracker_is_allowed_with_a_warning(machine):
    request = accepted({"name": "demo", "tool": "uv", "python": "3.10"}, machine)
    assert len(request.warnings) == 1 and "will not be able to import it" in request.warnings[0]
    assert accepted({"name": "demo", "tool": "uv", "python": "3.11"}, machine).warnings == ()


# --- the PyTorch build ------------------------------------------------------------------


@pytest.mark.parametrize("torch", [*HOSTILE, "tensorflow", "CPU", "cu132", 3, ["cpu"]])
def test_the_build_is_one_of_the_presets_by_name(machine, torch):
    problem = one_problem({"name": "demo", "tool": "uv", "torch": torch}, machine)
    assert problem.startswith(
        "the PyTorch build must be one of none, cpu, cuda, rocm, xpu, directml"
    )


@pytest.mark.parametrize(
    "platform, torch, python, reason",
    [
        ("darwin", "rocm", "3.12", "Linux and Windows only"),
        ("darwin", "cuda", "3.12", "Linux and Windows only"),
        ("linux", "directml", "3.12", "Windows only"),
        ("win32", "directml", "3.13", "needs Python 3.9 to 3.12"),
        ("linux", "cpu", "3.10", "needs Python 3.11 to 3.15"),
    ],
)
def test_a_build_that_does_not_apply_is_refused_with_the_reason(
    machine, tmp_path, platform, torch, python, reason
):
    there = make_machine(tmp_path, machine.tools, platform=platform)
    data = {"name": "demo", "tool": "uv", "torch": torch, "python": python}
    assert one_problem(data, there) == f"the {torch} build of PyTorch cannot be used here: {reason}"


def test_a_build_for_a_gpu_the_machine_lacks_is_allowed_with_a_warning(machine, tmp_path):
    amd = make_machine(
        tmp_path, machine.tools, platform="linux", find_gpu=lambda: "AMD Radeon RX 5700 XT"
    )
    request = accepted({"name": "demo", "tool": "uv", "torch": "cuda"}, amd)
    assert request.warnings == (
        "The GPU the tracker recorded for this machine (AMD Radeon RX 5700 XT) is not an "
        "NVIDIA GPU. If the machine has no other, the CUDA build will install but not use one.",
    )
    # An AMD card that PyTorch's own ROCm build has code for: nothing to say.
    newer = make_machine(
        tmp_path, machine.tools, platform="linux", find_gpu=lambda: "AMD Radeon RX 7900 XTX"
    )
    assert accepted({"name": "demo", "tool": "uv", "torch": "rocm"}, newer).warnings == ()
    # The GPU is only looked for when the build needs one.
    never = make_machine(tmp_path, machine.tools, platform="linux", find_gpu=lambda: 1 / 0)
    assert accepted({"name": "demo", "tool": "uv", "torch": "cpu"}, never).warnings == ()
    # A machine that has not been described yet gets no warning: nothing is known about it.
    unknown = make_machine(tmp_path, machine.tools, platform="linux", find_gpu=lambda: None)
    assert accepted({"name": "demo", "tool": "uv", "torch": "cuda"}, unknown).warnings == ()


def test_the_gpu_is_read_from_the_description_in_the_store_and_nothing_is_started(
    store, monkeypatch
):
    def forbidden(*args, **kwargs):
        raise AssertionError("checking a request must not start a program")

    monkeypatch.setattr(tools_module.subprocess, "run", forbidden)
    monkeypatch.setattr(tools_module.subprocess, "Popen", forbidden)
    (store / "cache").mkdir(parents=True, exist_ok=True)
    described = store / "cache" / "hardware.json"
    described.unlink(missing_ok=True)
    assert tools_module._gpu_name() is None, "not described yet"
    described.write_text(json.dumps({"gpu": "AMD Radeon RX 5700 XT"}), encoding="utf-8")
    assert tools_module._gpu_name() == "AMD Radeon RX 5700 XT"
    described.write_text(json.dumps({"cpu": "some processor"}), encoding="utf-8")
    assert tools_module._gpu_name() == "", "described, and without a GPU"
    assert sorted(entry.name for entry in store.iterdir()) == ["cache"], "nothing was written"


# --- packages ---------------------------------------------------------------------------

GOOD_PACKAGES = [
    "numpy",
    "numpy>=2",
    "numpy>=1.26,<3",
    "torch==2.1.0+cpu",
    "pkg==1.*",
    "pkg~=1.4",
    "pkg!=1.0",
    "pkg<2",
    "pkg>1",
    "name[extra]",
    "name[a,b]>=1,<2",
    "A.b_c-d",
    "x",
    "typing_extensions>=4.12.2",
    "pkg==1!2.0.post1",
    # Dots are part of many names; only the endings of archives are not.
    "zope.interface",
    "ruamel.yaml>=0.18",
    "backports.lzma",
    "zipp",
    "x.gz",
]
# Names that pip and uv read as a file in the directory they start in.
ARCHIVE_NAMES = [
    "payload.zip",
    "helpers.whl",
    "x.tar.gz",
    "setup.tgz",
    "a.tar",
    "a.tar.bz2",
    "a.tbz",
    "a.tar.xz",
    "a.txz",
    "a.tar.lz",
    "a.tlz",
    "a.tar.lzma",
    "a.tar.zst",
    "X.ZIP",
    "Payload.Whl",
    "payload.zip[extra]",
    "payload.zip==1.0",
    "x.tar.gz>=1,<2",
]
BAD_PACKAGES = [
    *HOSTILE,
    "-r",
    "-r requirements.txt",
    "-rrequirements.txt",
    "-e",
    "-e .",
    "--pre",
    "--index-url",
    "--index-url=https://example.org/simple",
    "--extra-index-url https://example.org/simple",
    "--find-links=/tmp",
    "--trusted-host",
    "--target=/usr",
    "-",
    "--",
    "git+https://example.org/x.git",
    "git+ssh://git@example.org/x.git",
    "https://example.org/x.whl",
    "http://example.org/x.tar.gz",
    "file:///tmp/x.whl",
    "x @ https://example.org/x.whl",
    "x@https://example.org/x.whl",
    "./x",
    "./x.whl",
    "../x",
    "x/y",
    "/abs/x",
    "x.whl/..",
    "C:/x.whl",
    "D:\\x.whl",
    "\\\\server\\share\\x.whl",
    "numpy >= 2",
    " numpy",
    "numpy ",
    "numpy>=2 --pre",
    "numpy>=2;rm",
    "numpy; python_version<'3'",
    "numpy>=",
    "numpy==",
    "numpy=2",
    "numpy===2",
    "numpy>=2,",
    "numpy,pandas",
    "numpy>=-2",
    "name[",
    "name[extra",
    "name]",
    "name[]",
    "name[a b]",
    "name[-a]",
    ".numpy",
    "_numpy",
    "numpy.",
    "x" * 201,
    None,
    3,
    ["numpy"],
    {"name": "numpy"},
]


@pytest.mark.parametrize("package", GOOD_PACKAGES)
def test_requirements_that_are_accepted(machine, package):
    request = accepted({"name": "demo", "tool": "uv", "packages": [package]}, machine)
    assert request.packages == (package,)


@pytest.mark.parametrize("package", BAD_PACKAGES)
def test_requirements_that_are_refused(machine, package):
    problem = one_problem({"name": "demo", "tool": "uv", "packages": [package]}, machine)
    assert problem.startswith("the package ") and "is not a plain requirement" in problem
    assert "\n" not in problem and "\x00" not in problem


@pytest.mark.parametrize("package", ARCHIVE_NAMES)
@pytest.mark.parametrize("dashboard", [False, True])
def test_a_package_named_like_an_archive_is_refused(machine, package, dashboard):
    """pip installs `payload.zip` from a file of that name, if one lies where it starts.

    A source archive is installed by running its own setup script. "No paths"
    has to hold for a name that is a path in everything but its spelling.
    """
    data = {"name": "demo", "tool": "venv", "packages": [package]}
    if dashboard:
        data["root"] = "store"
    problem = one_problem(data, machine, dashboard=dashboard)
    assert problem.startswith("the package ") and "named like an archive" in problem


def test_nothing_that_is_accepted_as_a_package_can_be_read_as_an_option_or_a_path():
    for package in GOOD_PACKAGES:
        assert PACKAGE.fullmatch(package)
        assert not package.startswith("-") and "/" not in package and "\\" not in package
        assert ":" not in package and " " not in package and "@" not in package


def test_at_most_forty_packages(machine):
    many = [f"pkg{number}" for number in range(MAX_PACKAGES)]
    assert accepted({"name": "demo", "tool": "uv", "packages": many}, machine).packages == tuple(
        many
    )
    problem = one_problem({"name": "demo", "tool": "uv", "packages": [*many, "more"]}, machine)
    assert problem == "at most 40 packages can be given, not 41"
    # A very long list is not walked through to the end.
    assert len(refused({"name": "demo", "tool": "uv", "packages": ["-x"] * 5000}, machine)) == 41


@pytest.mark.parametrize("packages", ["numpy", 3, {"numpy": "2"}, "numpy pandas"])
def test_packages_are_a_list(machine, packages):
    problem = one_problem({"name": "demo", "tool": "uv", "packages": packages}, machine)
    assert problem == "the packages must be a list of requirements"


# --- a package index, from the command line only ----------------------------------------


def test_an_index_is_accepted_from_the_command_line(machine):
    url = "https://download.pytorch.org/whl/cu134"
    data = {"name": "demo", "tool": "uv", "packages": ["einops"], "index_url": url}
    assert accepted(data, machine).index_url == url


@pytest.mark.parametrize(
    "url",
    [
        *HOSTILE,
        "ftp://example.org/simple",
        "file:///tmp/simple",
        "javascript:alert(1)",
        "example.org/simple",
        "-ihttps://example.org",
        "--index-url=https://example.org",
        "https://example.org/a b",
        "https://example.org/\nx",
        'https://example.org/"x"',
        "https://example.org/<x>",
        "https://" + "x" * 500,
        3,
        ["https://example.org"],
    ],
)
def test_an_index_must_be_a_plain_web_address(machine, url):
    data = {"name": "demo", "tool": "uv", "packages": ["einops"], "index_url": url}
    assert one_problem(data, machine).startswith("the package index must be an http or https")


def test_an_index_with_nothing_to_install_is_a_mistake(machine):
    data = {"name": "demo", "tool": "uv", "index_url": "https://example.org/simple"}
    assert one_problem(data, machine) == (
        "a package index was given, but there is nothing to install from it"
    )


def test_the_dashboard_cannot_name_an_index(machine):
    data = {
        "name": "demo",
        "tool": "uv",
        "root": "store",
        "packages": ["einops"],
        "index_url": "https://example.org/simple",
    }
    problem = one_problem(data, machine, dashboard=True)
    assert problem.startswith("a package index of your own is accepted on the command line only")


# --- where it goes, from the command line -----------------------------------------------


def test_outside_a_project_the_default_place_is_in_the_store(machine, tmp_path):
    for tool in ("uv", "venv", "pixi", "conda", "mamba"):
        request = accepted({"name": f"e-{tool}", "tool": tool}, machine)
        assert Path(request.location) == Path(os.path.realpath(tmp_path / "store/envs")) / (
            f"e-{tool}"
        )


def test_inside_a_project_the_default_place_is_in_the_project(machine, tmp_path):
    project = tmp_path / "work"
    project.mkdir()
    here = make_machine(tmp_path, machine.tools, project_root=project)
    places = {"uv": ".venv", "venv": ".venv", "pixi": "", "conda": ".conda", "mamba": ".conda"}
    for tool, place in places.items():
        request = accepted({"name": "demo", "tool": tool}, here)
        assert Path(request.location) == Path(os.path.realpath(project)) / place
        assert request.project is None, "no project is scaffolded unless one is asked for"


def test_in_store_means_the_store_also_inside_a_project(machine, tmp_path):
    """`--in-store`: what the command a read-only dashboard offers says for the store."""
    project = tmp_path / "work"
    project.mkdir()
    here = make_machine(tmp_path, machine.tools, project_root=project)
    in_the_store = Path(os.path.realpath(tmp_path / "store" / "envs" / "demo"))
    for tool in ("uv", "pixi", "conda"):
        request = accepted({"name": "demo", "tool": tool, "in_store": True}, here)
        assert Path(request.location) == in_the_store
    assert Path(accepted({"name": "demo", "tool": "uv", "in_store": False}, here).location) == (
        Path(os.path.realpath(project)) / ".venv"
    )
    # It says where, so it goes with neither a path nor a project, and it is true or false.
    for more in ({"path": "x"}, {"path": "x", "project": {"name": "x"}}):
        problem = one_problem({"name": "demo", "tool": "uv", "in_store": True, **more}, here)
        assert problem.startswith("--in-store says where the environment goes")
    assert one_problem({"name": "demo", "tool": "uv", "in_store": "yes"}, here) == (
        "in_store must be true or false"
    )
    # The dashboard names the store as a root instead.
    data = {"name": "demo", "tool": "uv", "root": "store", "in_store": True}
    assert refused(data, here, dashboard=True) == ["unknown field 'in_store'"]


def test_a_path_is_taken_from_the_working_directory_and_may_start_with_a_tilde(
    machine, tmp_path, monkeypatch
):
    request = accepted({"name": "demo", "tool": "uv", "path": "envs/one"}, machine)
    assert Path(request.location) == Path(os.path.realpath(tmp_path)) / "envs" / "one"
    absolute = str(tmp_path / "elsewhere" / "two")
    request = accepted({"name": "demo", "tool": "uv", "path": absolute}, machine)
    assert Path(request.location) == Path(os.path.realpath(absolute))

    home = tmp_path / "home"
    home.mkdir()
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setenv("USERPROFILE", str(home))
    request = accepted({"name": "demo", "tool": "uv", "path": "~/envs/three"}, machine)
    assert Path(request.location) == Path(os.path.realpath(home)) / "envs" / "three"


def test_the_recorded_location_has_every_link_resolved(machine, tmp_path):
    real = tmp_path / "real"
    real.mkdir()
    link(real, tmp_path / "shortcut")
    request = accepted({"name": "demo", "tool": "uv", "path": "shortcut/env"}, machine)
    assert Path(request.location) == Path(os.path.realpath(real)) / "env"


@pytest.mark.parametrize("path", ["a\nb", "a\x00b", "a\x1b[2Jb", "a\u202eb", "", 3, ["a"]])
def test_a_path_with_something_invisible_in_it_is_refused(machine, path):
    problem = one_problem({"name": "demo", "tool": "uv", "path": path}, machine)
    assert problem == "the path must be text without control characters"


def test_an_environment_is_never_created_over_something_that_exists(machine, tmp_path):
    (tmp_path / "taken").mkdir()
    (tmp_path / "file").write_text("x", encoding="utf-8")
    link(tmp_path / "taken", tmp_path / "linked")
    for path in ("taken", "file", "linked"):
        for tool in ("uv", "venv", "conda", "mamba"):
            problem = one_problem({"name": "demo", "tool": tool, "path": path}, machine)
            assert "already exists" in problem


def test_pixi_may_use_a_directory_that_exists_but_not_one_with_an_environment(machine, tmp_path):
    work = tmp_path / "work"
    work.mkdir()
    (work / "notes.txt").write_text("mine", encoding="utf-8")
    data = {"name": "demo", "tool": "pixi", "path": "work"}
    assert accepted(data, machine).has_manifest is False

    (work / "pixi.toml").write_text("[workspace]\n", encoding="utf-8")
    request = accepted(data, machine)
    assert request.has_manifest is True
    runs = [step.argv[1] for step in plan(request, machine.tools) if step.kind == "run"]
    assert runs == ["install"], "no pixi init: the manifest that is there is used"

    (work / ".pixi").mkdir()
    assert "already holds a pixi environment" in one_problem(data, machine)
    (work / ".pixi").rmdir()
    (work / ".tt-env.json").write_text("{}", encoding="utf-8")
    assert "already holds a pixi environment" in one_problem(data, machine)

    other = tmp_path / "other"
    other.mkdir()
    (other / "pyproject.toml").write_text("[project]\n", encoding="utf-8")
    assert "pyproject.toml" in one_problem(
        {"name": "demo", "tool": "pixi", "path": "other"}, machine
    )
    (tmp_path / "file").write_text("x", encoding="utf-8")
    assert "is not a directory" in one_problem(
        {"name": "demo", "tool": "pixi", "path": "file"}, machine
    )
    (work / ".tt-env.json").unlink()
    link(work, tmp_path / "linked")
    # The link is followed, as everything is that the user typed.
    assert accepted({"name": "demo", "tool": "pixi", "path": "linked"}, machine).has_manifest


def test_pixi_keeps_the_python_of_a_manifest_that_is_already_there(machine, tmp_path):
    """A project's own pixi.toml says which Python it wants. Only --python changes that."""
    work = tmp_path / "work"
    work.mkdir()
    pinned = '[workspace]\nchannels = ["conda-forge"]\n\n[dependencies]\npython = "3.11.*"\n'
    (work / "pixi.toml").write_text(pinned, encoding="utf-8")
    manifest = str(Path(os.path.realpath(work)) / "pixi.toml")
    pixi = machine.tools["pixi"].path
    data = {"name": "demo", "tool": "pixi", "path": "work", "packages": ["einops"]}

    request = accepted(data, machine)
    assert request.has_manifest and request.keeps_python and request.warnings == ()
    steps = plan(request, machine.tools)
    assert [step.argv for step in steps if step.kind == "run"] == [
        (pixi, "install", "--manifest-path", manifest),
        (pixi, "add", "--manifest-path", manifest, "--pypi", "einops"),
    ]
    # Which Python that is, is not known here, so none is recorded.
    record = json.loads(next(step.text for step in steps if step.path == request.registry))
    assert record["demo"]["python"] == ""

    # Asked for by name, the version is set in the manifest, and that is said first.
    request = accepted({**data, "python": "3.12"}, machine)
    assert request.has_manifest and not request.keeps_python
    assert [step.argv for step in plan(request, machine.tools) if step.kind == "run"][0] == (
        pixi,
        "add",
        "--manifest-path",
        manifest,
        "python=3.12.*",
    )
    (warning,) = request.warnings
    assert "pixi.toml" in warning and "3.12" in warning and "replace" in warning
    # A manifest the tracker creates itself gets the version, asked for or not.
    fresh = accepted({"name": "demo", "tool": "pixi", "path": "fresh"}, machine)
    assert not fresh.keeps_python and fresh.warnings == ()
    runs = [step.argv for step in plan(fresh, machine.tools) if step.kind == "run"]
    assert [argv[1] for argv in runs] == ["init", "add"] and runs[1][-1] == "python=3.12.*"


# --- where it goes, from the dashboard --------------------------------------------------


@pytest.fixture
def rooted(machine, tmp_path):
    """A machine with one workspace root that holds a directory."""
    root = tmp_path / "ml"
    (root / "projects").mkdir(parents=True)
    return make_machine(tmp_path, machine.tools, roots=(root,))


def dashboard(**fields):
    return {"name": "demo", "tool": "uv", "root": "store", "path": "", **fields}


def test_the_store_root_always_means_envs_and_the_name(rooted, tmp_path):
    request = accepted(dashboard(), rooted, dashboard=True)
    assert Path(request.location) == Path(os.path.realpath(tmp_path / "store/envs/demo"))
    assert request.as_dict() == {
        "name": "demo",
        "tool": "uv",
        "python": "3.12",
        "torch": "none",
        "gpu_target": None,
        "packages": [],
        "root": "store",
        "path": "",
        "register_as": None,
        "project": None,
    }
    problem = one_problem(dashboard(path="elsewhere"), rooted, dashboard=True)
    assert problem.startswith("with the store as the root the path must be empty")
    problems = refused(dashboard(project={"name": "demo"}), rooted, dashboard=True)
    assert problems == ["a project needs a workspace root: the store holds environments only"]


def test_a_workspace_root_takes_a_relative_path(rooted, tmp_path):
    root = Path(os.path.realpath(tmp_path / "ml"))
    for path, expected in (
        ("projects/new", root / "projects" / "new"),
        ("fresh", root / "fresh"),
        ("a/b/c", root / "a" / "b" / "c"),
    ):
        request = accepted(dashboard(root="0", path=path), rooted, dashboard=True)
        assert Path(request.location) == expected
        assert (request.root, request.path) == ("0", path)
    # The id may arrive as a number.
    assert accepted(dashboard(root=0, path="fresh"), rooted, dashboard=True).root == "0"


@pytest.mark.parametrize("root", ["1", "99", "-1", "0x0", "00000", " 0", "store ", "", None, 1.0])
def test_a_root_must_be_one_that_is_configured(rooted, root):
    problem = one_problem(dashboard(root=root, path="x"), rooted, dashboard=True)
    assert "root" in problem
    # In particular a root is never a path.
    for hostile in ("/", "C:\\", "..", "~"):
        assert "root" in one_problem(dashboard(root=hostile, path="x"), rooted, dashboard=True)


@pytest.mark.parametrize(
    "path",
    [
        "..",
        "../x",
        "x/..",
        "x/../../y",
        "projects/../../outside",
        ".",
        "./x",
        "x/./y",
        "/abs",
        "/",
        "//server/share",
        "x//y",
        "x/",
        "C:/x",
        "C:x",
        "x:stream",
        "x\\y",
        "..\\x",
        "C:\\x",
        "\\\\server\\share\\x",
        "x\ny",
        "x\x00y",
        "x\x1by",
        "con",
        "x/NUL/y",
        "x/com1.txt",
        "x.",
        "x ",
        " x",
        "x/ /y",
        "...",
        "x" * 1001,
        3,
        ["x"],
    ],
)
def test_a_path_that_could_leave_its_root_is_refused(rooted, path):
    problem = one_problem(dashboard(root="0", path=path), rooted, dashboard=True)
    assert problem.startswith("the path")
    assert "\n" not in problem and "\x00" not in problem


def test_a_path_through_a_link_is_refused_wherever_the_link_points(rooted, tmp_path):
    root = tmp_path / "ml"
    outside = tmp_path / "outside"
    outside.mkdir()
    link(outside, root / "escape")
    link(root / "projects", root / "alias")  # a link that stays inside the root
    for path in ("escape", "escape/env", "alias", "alias/env", "projects/../escape/env"):
        problem = one_problem(dashboard(root="0", path=path), rooted, dashboard=True)
        assert problem.startswith("the path")
    assert "passes through a link" in one_problem(
        dashboard(root="0", path="alias/env"), rooted, dashboard=True
    )
    (root / "file").write_text("x", encoding="utf-8")
    assert "not a directory" in one_problem(
        dashboard(root="0", path="file/env"), rooted, dashboard=True
    )
    assert list(outside.iterdir()) == []


def file_link(target: Path, name: Path) -> bool:
    """Make `name` a symbolic link to a file. False where this account may not create one."""
    try:
        os.symlink(target, name)
    except OSError:
        return False  # Windows without the right to create symbolic links
    return True


def test_the_dashboard_never_builds_on_a_pixi_manifest_that_is_already_there(rooted, tmp_path):
    """A pixi.toml decides channels, package indexes and dependencies, one by path included.

    The directory may have arrived from elsewhere, and a request from a
    browser names no package index and no program. So the dashboard creates a
    pixi environment only where the manifest is its own.
    """
    projects = tmp_path / "ml" / "projects"
    (projects / "notes.txt").write_text("mine", encoding="utf-8")
    data = dashboard(tool="pixi", root="0", path="projects")
    assert accepted(data, rooted, dashboard=True).has_manifest is False

    arrived = (
        '[workspace]\nchannels = ["https://example.invalid/channel"]\n\n'
        '[pypi-options]\nindex-url = "https://example.invalid/simple"\n\n'
        '[pypi-dependencies]\nx = { path = "./x" }\n'
    )
    for name, text in (("pixi.toml", arrived), ("pixi.lock", "version: 6\n")):
        (projects / name).write_text(text, encoding="utf-8")
        for request in (data, {**data, "project": {"name": "toy"}}):
            problem = one_problem(request, rooted, dashboard=True)
            assert f"already has a {name}" in problem and "tt env create" in problem
        (projects / name).unlink()
    # The command line may: the user typed it, in a directory of their choice.
    (projects / "pixi.toml").write_text(arrived, encoding="utf-8")
    typed = {"name": "demo", "tool": "pixi", "path": str(projects)}
    assert accepted(typed, rooted).has_manifest is True


def test_the_dashboard_refuses_a_link_where_pixi_would_write(rooted, tmp_path):
    """pixi adds lines to .gitignore and .gitattributes: through a link, outside the root."""
    projects = tmp_path / "ml" / "projects"
    outside = tmp_path / "outside.txt"
    outside.write_text("not in the workspace root\n", encoding="utf-8")
    data = dashboard(tool="pixi", root="0", path="projects")
    for name in (".gitignore", ".gitattributes", "pixi.toml", "pixi.lock"):
        if not file_link(outside, projects / name):
            pytest.skip("this account may not create symbolic links")
        for request in (data, {**data, "project": {"name": "toy"}}):
            problem = one_problem(request, rooted, dashboard=True)
            assert name in problem
        (projects / name).unlink()
    assert outside.read_text(encoding="utf-8") == "not in the workspace root\n"
    # A .gitignore that is a plain file is fine: pixi adds its lines to it.
    (projects / ".gitignore").write_text("*.pt\n", encoding="utf-8")
    assert accepted(data, rooted, dashboard=True)


def test_inside_root_on_its_own(tmp_path):
    root = tmp_path / "ml"
    (root / "a").mkdir(parents=True)
    real = Path(os.path.realpath(root))
    assert inside_root(root, "") == (real, None)
    assert inside_root(root, "a") == (real / "a", None)
    assert inside_root(root, "a/new/deeper") == (real / "a" / "new" / "deeper", None)
    assert inside_root(root, "..")[0] is None
    assert inside_root(tmp_path / "missing", "a") == (None, "the workspace root does not exist")
    (tmp_path / "file").write_text("x", encoding="utf-8")
    assert inside_root(tmp_path / "file", "a") == (None, "the workspace root is not a directory")
    # The root itself may be reached through a link: it is the user's own setting.
    link(root, tmp_path / "shortcut")
    assert inside_root(tmp_path / "shortcut", "a") == (real / "a", None)


@pytest.mark.skipif(sys.platform != "win32", reason="short names are a Windows thing")
def test_a_path_is_recorded_as_it_is_on_disk_not_as_it_was_typed(rooted, tmp_path):
    """Windows also knows a directory by a short name, and by any spelling of its case.

    `tt env remove --delete` compares the recorded path with the real one, so
    a path recorded under another spelling could never be deleted again.
    """
    root = tmp_path / "ml"
    (root / "LongDirectoryName").mkdir()
    on_disk = str(Path(os.path.realpath(root)) / "LongDirectoryName" / "env")
    # Compared as text: two paths that differ only in case are equal to Windows.
    assert str(inside_root(root, "LONGDIRECTORYNAME/env")[0]) == on_disk
    request = accepted(dashboard(root="0", path="longdirectoryname/env"), rooted, dashboard=True)
    assert request.location == on_disk
    if not (root / "LONGDI~1").is_dir():
        pytest.skip("this volume keeps no short names")
    assert str(inside_root(root, "LONGDI~1/env")[0]) == on_disk


@pytest.mark.skipif(sys.platform != "win32", reason="what a name may hold differs by system")
@pytest.mark.parametrize("path", ["a<b", 'a"b', "a|b", "a*b", "a?b", "x/a>b/y"])
def test_a_name_windows_cannot_have_is_refused_before_a_job_fails_on_it(rooted, path):
    problem = one_problem(dashboard(root="0", path=path), rooted, dashboard=True)
    assert problem.startswith("the path") and "cannot be a directory name on Windows" in problem


def test_the_directories_below_a_root_are_listed_for_a_picker(tmp_path):
    root = tmp_path / "ml"
    outside = tmp_path / "outside"
    for directory in (root / "vae", root / "Alpha" / "inner", root / ".hidden", outside / "secret"):
        directory.mkdir(parents=True)
    (root / "vae" / "tt.toml").write_text('project = "vae"\n', encoding="utf-8")
    (root / "notes.txt").write_text("x", encoding="utf-8")
    link(outside, root / "escape")

    assert list_directories(root, "") == (
        [{"name": "Alpha", "project": False}, {"name": "vae", "project": True}],
        False,
    )
    assert list_directories(root, "Alpha") == ([{"name": "inner", "project": False}], False)
    assert list_directories(root, "Alpha/inner") == ([], False)
    # A file, a link, a name that starts with a dot and anything outside are never listed.
    for path in ("escape", "escape/secret", "..", "../outside", "notes.txt", "missing", "C:/"):
        with pytest.raises(ValueError, match="the path"):
            list_directories(root, path)
    with pytest.raises(ValueError, match="the workspace root does not exist"):
        list_directories(tmp_path / "gone", "")

    for number in range(MAX_DIRECTORIES + 3):
        (root / "many" / f"d{number:04d}").mkdir(parents=True)
    listed, more = list_directories(root, "many")
    assert len(listed) == MAX_DIRECTORIES == 500 and more is True
    assert listed[0]["name"] == "d0000" and listed[-1]["name"] == "d0499"


def test_a_missing_root_is_a_problem_of_the_request(machine, tmp_path):
    gone = make_machine(tmp_path, machine.tools, roots=(tmp_path / "gone",))
    assert one_problem(dashboard(root="0", path="x"), gone, dashboard=True) == (
        "the workspace root does not exist"
    )


def test_a_project_from_the_dashboard(rooted, tmp_path):
    root = Path(os.path.realpath(tmp_path / "ml"))
    data = dashboard(root="0", path="projects/vae", project={"name": "my vae"}, tool="venv")
    request = accepted(data, rooted, dashboard=True)
    assert Path(request.location) == root / "projects" / "vae" / ".venv"
    assert request.project.name == "my vae"
    assert Path(request.project.directory) == root / "projects" / "vae"
    assert request.project.git is None and request.project.skip == ()
    assert request.as_dict()["project"] == {"name": "my vae"}
    assert accepted({**data, "tool": "pixi"}, rooted, dashboard=True).location == (
        request.project.directory
    )
    assert Path(accepted({**data, "tool": "conda"}, rooted, dashboard=True).location) == (
        root / "projects" / "vae" / ".conda"
    )

    for project in ("vae", ["vae"], {}, {"name": ""}, {"name": "../x"}, {"name": "a/b"}):
        problems = refused({**data, "project": project}, rooted, dashboard=True)
        assert any("project" in problem for problem in problems)
    problems = refused({**data, "project": {"name": "vae", "git": True}}, rooted, dashboard=True)
    assert problems == ["unknown project field 'git'"]


# --- registering for a backend ----------------------------------------------------------


def test_outside_a_project_the_registration_goes_to_the_global_file(machine):
    request = accepted({"name": "demo", "tool": "uv", "register_as": "cpu"}, machine)
    assert request.register.backend == "cpu" and request.register.layer == "global"
    assert Path(request.register.file) == settings.global_config_path()
    assert request.as_dict()["register_as"] == "cpu"


def test_inside_a_project_the_registration_goes_to_the_local_file(machine, tmp_path, monkeypatch):
    project = tmp_path / "work"
    project.mkdir()
    (project / "tt.toml").write_text('project = "work"\n', encoding="utf-8")
    monkeypatch.setenv("TT_PROJECT_DIR", str(project))
    settings._forget()
    data = {"name": "demo", "tool": "uv", "register_as": "rocm", "path": "env"}
    request = accepted(data, machine)
    assert request.register.layer == "local"
    assert Path(request.register.file) == project / "tt.local.toml"
    chosen = accepted({**data, "target": "global"}, machine)
    assert chosen.register.layer == "global"
    assert Path(chosen.register.file) == settings.global_config_path()


def test_a_local_file_that_was_already_there_is_not_written_to_unapproved(
    machine, tmp_path, monkeypatch
):
    project = tmp_path / "work"
    project.mkdir()
    planted = 'store = "elsewhere"\n'
    (project / "tt.local.toml").write_text(planted, encoding="utf-8")
    monkeypatch.setenv("TT_PROJECT_DIR", str(project))
    settings._forget()
    data = {"name": "demo", "tool": "uv", "register_as": "cpu", "path": "env"}
    problem = one_problem(data, machine)
    assert problem.startswith("the environment cannot be registered for cpu:")
    assert "has not been approved" in problem
    assert not settings.is_trusted(project)
    assert (project / "tt.local.toml").read_text(encoding="utf-8") == planted
    # Once the user has approved the project it is fine.
    settings.trust_project(project)
    assert accepted(data, machine).register.layer == "local"


@pytest.mark.parametrize("backend", [*HOSTILE, "a.b", "-x", "x" * 65, 3, ["cpu"]])
def test_a_backend_is_a_plain_name(machine, backend):
    problem = one_problem({"name": "demo", "tool": "uv", "register_as": backend}, machine)
    assert problem.startswith("the backend to register for must be a name")


def test_where_to_register_means_nothing_without_a_backend(machine):
    problem = one_problem({"name": "demo", "tool": "uv", "target": "global"}, machine)
    assert "--register-as" in problem
    data = {"name": "demo", "tool": "uv", "register_as": "cpu", "target": "project"}
    assert one_problem(data, machine) == "the settings file to register in must be global or local"


def test_the_dashboard_registers_built_in_backends_in_the_global_file_only(
    rooted, tmp_path, monkeypatch
):
    project = tmp_path / "work"
    project.mkdir()
    (project / "tt.toml").write_text('project = "work"\n', encoding="utf-8")
    monkeypatch.setenv("TT_PROJECT_DIR", str(project))
    settings._forget()
    request = accepted(dashboard(register_as="rocm"), rooted, dashboard=True)
    assert request.register.layer == "global"
    assert Path(request.register.file) == rooted.config_dir / "config.toml"
    problem = one_problem(dashboard(register_as="custom"), rooted, dashboard=True)
    assert (
        problem == "the backend to register for must be one of rocm, cuda, xpu, directml, mps, cpu"
    )


def test_registering_over_a_backend_that_has_an_environment_is_said(machine):
    settings.set_value(settings.global_config_path(), "backends.environments.cpu", {"venv": "x"})
    request = accepted({"name": "demo", "tool": "uv", "register_as": "cpu"}, machine)
    assert request.warnings == (
        "Backend cpu already has an environment in the settings; this one takes its place.",
    )


# --- the registry -----------------------------------------------------------------------


def test_a_name_that_is_recorded_already_is_refused(machine):
    record = {
        "tool": "uv",
        "path": str(Path(os.path.realpath(machine.cwd)) / "old"),
        "python": "3.12",
        "torch": "none",
        "created": 1.0,
        "entry": {"venv": "old"},
    }
    machine.registry.write_text(
        json.dumps({"version": 1, "envs": {"demo": record}}), encoding="utf-8"
    )
    problem = one_problem({"name": "demo", "tool": "uv"}, machine)
    assert problem.startswith("an environment called demo is recorded already")
    assert accepted({"name": "other", "tool": "uv"}, machine)


def test_a_new_environment_is_not_called_like_a_backend_that_has_another_one(machine, tmp_path):
    """`tt env list` would show two rows called cpu, and check and remove reach only one."""
    by_hand = {"venv": str(Path(os.path.realpath(tmp_path)) / "by-hand")}
    settings.set_value(settings.global_config_path(), "backends.environments.cpu", by_hand)
    for data, options in (
        ({"name": "cpu", "tool": "uv"}, {}),
        ({"name": "cpu", "tool": "uv", "register_as": "cuda"}, {}),
        ({"name": "cpu", "tool": "uv", "root": "store"}, {"dashboard": True}),
    ):
        problem = one_problem(data, machine, **options)
        assert problem.startswith("cpu is the name of a backend that has another environment")
    # Taking the backend over is what a name like that usually means, and is fine.
    request = accepted({"name": "cpu", "tool": "uv", "register_as": "cpu"}, machine)
    assert "takes its place" in request.warnings[0]
    # So is the name of a backend that already runs in the very directory this one goes to.
    assert accepted({"name": "cpu", "tool": "uv", "path": "by-hand"}, machine)
    assert accepted({"name": "cuda", "tool": "uv"}, machine), "a backend without an environment"


def test_a_registry_that_cannot_be_read_stops_a_request_before_anything_is_created(machine):
    machine.registry.write_text("not json", encoding="utf-8")
    problem = one_problem({"name": "demo", "tool": "uv"}, machine)
    assert problem.startswith("the list of environments (envs.json) is not valid JSON")
    assert machine.registry.read_text(encoding="utf-8") == "not json"


# --- what a tool cannot do --------------------------------------------------------------


def test_an_old_pixi_is_refused_for_a_build_that_needs_an_index(machine, tmp_path):
    tools = {**machine.tools, "pixi": Tool("pixi", machine.tools["pixi"].path, "0.62.0")}
    linux = make_machine(tmp_path, tools, platform="linux")
    problems = refused({"name": "demo", "tool": "pixi", "torch": "cpu", "python": "3.12"}, linux)
    assert len(problems) == 1 and "pixi 0.62.0 cannot take a package from another" in problems[0]
    assert accepted({"name": "demo", "tool": "pixi", "torch": "cuda", "python": "3.12"}, linux)


def test_a_batch_file_is_never_handed_an_argument_cmd_would_act_on(machine, tmp_path):
    """On Windows a .cmd or .bat tool runs through cmd.exe, whatever was asked for."""
    tools = {**machine.tools, "uv": Tool("uv", "C:\\tools\\uv.cmd", "0.13.6")}
    there = make_machine(tmp_path, tools)
    data = {"name": "demo", "tool": "uv", "packages": ["numpy>=2"]}
    problem = one_problem(data, there)
    assert "uv.cmd is a batch file" in problem and "numpy>=2" in problem
    # Without such a character the batch file is fine, and so is a real program.
    assert accepted({**data, "packages": ["numpy"]}, there)
    assert accepted(data, machine)


# --- a project without an environment ---------------------------------------------------


def test_a_project_is_named_after_its_directory(machine, tmp_path):
    project, problems, warnings = validate_project("work/my-vae", None, False, machine)
    assert problems == [] and warnings == []
    assert project.name == "my-vae" and project.git is None and project.skip == ()
    assert Path(project.directory) == Path(os.path.realpath(tmp_path)) / "work" / "my-vae"
    assert validate_project("work/my-vae", "Other name", False, machine)[0].name == "Other name"


def test_a_directory_that_is_a_project_already_is_refused(machine, tmp_path):
    work = tmp_path / "work"
    work.mkdir()
    (work / "train.py").write_text("print('mine')\n", encoding="utf-8")
    (work / ".gitignore").write_text("*.pt\n", encoding="utf-8")
    project, problems, warnings = validate_project("work", None, False, machine)
    assert problems == [] and project.skip == ("train.py", ".gitignore")
    assert len(warnings) == 2 and "tt.local.toml" in warnings[1]

    (work / "tt.toml").write_text("", encoding="utf-8")
    project, problems, _ = validate_project("work", None, False, machine)
    assert project is None and len(problems) == 1 and "is a project already" in problems[0]


def test_what_else_is_wrong_with_a_project(machine, tmp_path):
    assert "git is not installed" in validate_project("work", None, True, machine)[1][0]
    with_git = make_machine(tmp_path, machine.tools, git="/usr/bin/git")
    assert validate_project("work", None, True, with_git)[0].git == "/usr/bin/git"
    for name in ("../x", "a/b", "", ".hidden", "x" * 65):
        project, problems, _ = validate_project("work", name, False, machine)
        assert project is None and "the project name must start with" in problems[0]
    assert validate_project(".hidden", None, False, machine)[0] is None
    assert validate_project(None, None, False, machine)[1] == ["a project needs a directory"]
    (tmp_path / "file").write_text("x", encoding="utf-8")
    assert "is not a directory" in validate_project("file", None, False, machine)[1][0]
