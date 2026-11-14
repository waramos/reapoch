"""What a run's records may say once they are shown or shared.

`store/shareable.py` holds the rules, field by field, and both `tt export` and
the dashboard API apply them. The tests here take the module on its own, then
check that the two callers give the same answer for the same run. The last
section is about who may read the directories the store creates.
"""

from __future__ import annotations

import copy
import json
import os
import stat
import zipfile
from pathlib import Path

import pytest

import training_tracker as tt
from training_tracker._util import atomic_write_json
from training_tracker.store import JsonlWriter, RunReader
from training_tracker.store.shareable import (
    LOCAL_STATUS_KEYS,
    final_component,
    is_absolute_path,
    shareable_argv,
    shareable_environment,
    shareable_launch,
    shareable_name,
    shareable_provenance,
    shareable_status,
)

HIDDEN = "not-a-real-value"
REDACTED = "<redacted>"

# --- paths and names -----------------------------------------------------------


@pytest.mark.parametrize(
    "value",
    [
        "D:/data",
        "D:\\data",
        "d:\\",
        "\\\\nas\\share\\runs",
        "//nas/share/runs",
        "/data",
        "/srv/project/train.py",
        "/",
        "\\data",
        "~",
        "~/data",
        "~someone/data",
    ],
)
def test_an_absolute_path_is_recognised_in_either_style(value):
    assert is_absolute_path(value)


@pytest.mark.parametrize(
    "value",
    [
        "",
        "data",
        "data/set",
        "data\\set",
        "./data",
        "../data",
        "D:data",
        "D:",
        "lr=0.1",
        "--config=/srv/base.toml",
        "https://example.com/data",
        "s3://bucket/key",
        "a:b",
        None,
        3,
        ["/data"],
        b"/data",
    ],
)
def test_anything_else_is_not_an_absolute_path(value):
    assert not is_absolute_path(value)


@pytest.mark.parametrize(
    ("path", "last"),
    [
        ("D:/venvs/example", "example"),
        ("D:\\venvs\\example\\", "example"),
        ("/opt/envs/example/", "example"),
        ("\\\\nas\\share\\runs", "runs"),
        ("mixed/separators\\and//doubled", "doubled"),
        ("plain", "plain"),
        ("C:\\", "C:"),
        ("/", "/"),
        ("", ""),
    ],
)
def test_final_component_is_the_last_part_of_a_path(path, last):
    assert final_component(path) == last
    assert shareable_name(path) == last


@pytest.mark.parametrize("value", [None, 3, 0.5, True, ["D:/venvs/example"], {"name": "x"}])
def test_a_name_that_is_not_text_is_left_alone(value):
    assert shareable_name(value) == value


# --- command lines -------------------------------------------------------------

ARGV = [
    "/srv/project/train.py",
    "--config=/srv/configs/base.toml",
    "D:\\work\\data",
    "out=\\\\nas\\share\\runs",
    "--cache",
    "~/cache",
    "/opt/odd=name/tool",
    "C:\\odd\\name=/srv/data",
    "lr=0.1",
    "relative/path.txt",
    "--flag",
    f"api_key={HIDDEN}",
    "--hf-token",
    HIDDEN,
    f"--password={HIDDEN}",
    f"--secrets-file=/srv/{HIDDEN}.txt",
    7,
    None,
]
SHOWN_ARGV = [
    "train.py",
    "--config=base.toml",
    "data",
    "out=runs",
    "--cache",
    "cache",
    "tool",
    "data",
    "lr=0.1",
    "relative/path.txt",
    "--flag",
    f"api_key={REDACTED}",
    "--hf-token",
    REDACTED,
    f"--password={REDACTED}",
    f"--secrets-file={REDACTED}",
    7,
    None,
]


def test_a_command_line_loses_directories_and_credential_values():
    assert shareable_argv(ARGV) == SHOWN_ARGV
    assert shareable_argv(SHOWN_ARGV) == SHOWN_ARGV, "cleaning twice changes nothing more"
    assert HIDDEN not in json.dumps(shareable_argv(ARGV))
    assert shareable_argv([]) == []


@pytest.mark.parametrize("value", [None, "/srv/project/train.py --lr 0.1", 3, {"argv": ["/x/y"]}])
def test_a_command_that_is_not_a_list_is_returned_unchanged(value):
    assert shareable_argv(value) == value


# --- provenance.json -----------------------------------------------------------


def _provenance():
    return {
        "code": {"available": True, "commit": "0" * 40, "dirty": False},
        "command": {
            "argv": ["/srv/project/train.py", f"api_key={HIDDEN}", "lr=0.1"],
            "entry": "train.py",
            "cwd_in_repo": "experiments",
        },
        "environment": {
            "kind": "venv",
            # A run that never called init() has the environment's path as its name.
            "name": "D:/venvs/example",
            "python": "3.12.0",
            "fingerprint": "0123456789ab",
            "packages": ["example==1.0", "other==2.0"],
            "launched_as": {
                "kind": "venv",
                "name": "/opt/envs/example",
                "path": "D:/venvs/example",
                "manifest": "D:/work/example/pixi.toml",
                "anything_else": "D:/work/example",
            },
        },
        "env_vars": {
            "TT_HOME": "named-so-dropped-whatever-it-holds",
            "TT_RUN_DIR": "/data/store/runs/20260101-000000-abcd",
            "VIRTUAL_ENV": "D:/venvs/example",
            "PYTORCH_KERNEL_CACHE_PATH": "~/.cache/kernels",
            "PYTORCH_HOME": "\\\\nas\\share\\torch",
            "PYTORCH_ENABLE_MPS_FALLBACK": "1",
            "PIXI_ENVIRONMENT_NAME": "rocm",
            "CUDA_VISIBLE_DEVICES": "0",
            "TT_BACKEND": "cpu",
        },
        "config_sources": {
            "config_file": "/srv/clients/example/base.toml",
            "overrides": {"lr": 0.1},
            "unknown_keys": [],
        },
        "datasets": {"mnist": {"sha256": "1" * 64, "files": 4}},
        "seed": None,
        "backend": {"backend": "cpu"},
        "local": {
            "host": "lab-box-17",
            "user": "someone",
            "cwd": "/srv/project",
            "git_root": "/srv/project",
            "interpreter": "D:/venvs/example/Scripts/python.exe",
            "prefix": "D:/venvs/example",
            "env": {"VIRTUAL_ENV": "D:/venvs/example"},
            "launched_as": {"kind": "venv", "path": "D:/venvs/example"},
        },
    }


SHARED_PROVENANCE = {
    "code": {"available": True, "commit": "0" * 40, "dirty": False},
    "command": {
        "argv": ["train.py", f"api_key={REDACTED}", "lr=0.1"],
        "entry": "train.py",
        "cwd_in_repo": "experiments",
    },
    "environment": {
        "kind": "venv",
        "name": "example",
        "python": "3.12.0",
        "fingerprint": "0123456789ab",
        "packages": ["example==1.0", "other==2.0"],
        "launched_as": {"kind": "venv", "name": "example"},
    },
    "env_vars": {
        "PYTORCH_ENABLE_MPS_FALLBACK": "1",
        "PIXI_ENVIRONMENT_NAME": "rocm",
        "CUDA_VISIBLE_DEVICES": "0",
        "TT_BACKEND": "cpu",
    },
    "config_sources": {"config_file": "base.toml", "overrides": {"lr": 0.1}, "unknown_keys": []},
    "datasets": {"mnist": {"sha256": "1" * 64, "files": 4}},
    "seed": None,
    "backend": {"backend": "cpu"},
}


def test_provenance_loses_the_local_block_and_every_directory():
    shared = shareable_provenance(_provenance())
    assert shared == SHARED_PROVENANCE
    text = json.dumps(shared)
    for private in ("lab-box-17", "someone", "D:/", "/srv", "/opt", "/data", "nas", HIDDEN):
        assert private not in text
    assert shareable_provenance(shared) == shared, "cleaning twice changes nothing more"


def test_provenance_of_an_unexpected_shape_is_not_passed_through():
    """An imported run can hold anything; what cannot be judged field by field is dropped."""
    assert shareable_provenance(None) == {}
    assert shareable_provenance(["local", "D:/venvs/example"]) == {}
    odd = {
        "environment": "D:/venvs/example",
        "env_vars": ["VIRTUAL_ENV=D:/venvs/example"],
        "command": {"argv": "/srv/project/train.py", "entry": None},
        "config_sources": {"config_file": None},
        "local": "lab-box-17",
    }
    assert shareable_provenance(odd) == {
        "environment": {},
        "env_vars": {},
        "command": {"argv": "/srv/project/train.py", "entry": None},
        "config_sources": {"config_file": None},
    }
    assert shareable_provenance({"code": {"commit": None}}) == {"code": {"commit": None}}


def test_a_relative_config_file_and_environment_name_keep_only_their_last_part():
    shared = shareable_provenance(
        {"config_sources": {"config_file": "configs/base.toml"}, "environment": {"name": "envs/x"}}
    )
    assert shared == {"config_sources": {"config_file": "base.toml"}, "environment": {"name": "x"}}
    assert shareable_environment({"kind": "pixi", "name": "rocm", "lock_sha256": None}) == {
        "kind": "pixi",
        "name": "rocm",
        "lock_sha256": None,
    }
    assert shareable_environment("D:/venvs/example") == {}


# --- launch.json and queue requests --------------------------------------------

PIXI_ROCM = {"kind": "pixi", "name": "rocm"}


@pytest.mark.parametrize(
    ("spec", "shown"),
    [
        ({"kind": "pixi", "name": "rocm", "manifest": "/srv/pixi.toml"}, PIXI_ROCM),
        ({"kind": "pixi", "name": "envs/rocm"}, PIXI_ROCM),
        ({"kind": "venv", "path": "D:/venvs/example"}, {"kind": "venv"}),
        ({"kind": "python", "path": "/opt/python/bin/python3"}, {"kind": "python"}),
        ({"kind": "current"}, {"kind": "current"}),
        ({"kind": "venv", "name": ""}, {"kind": "venv"}),
        ({"kind": "venv", "name": 7}, {"kind": "venv"}),
        ({"kind": "D:/venvs/example"}, {"kind": "example"}),
        ({"path": "D:/venvs/example"}, {}),
        ("venv:D:/venvs/example", {}),
        (None, {}),
    ],
)
def test_an_environment_choice_keeps_its_kind_and_a_bare_name(spec, shown):
    assert shareable_launch({"environment": spec}) == {"environment": shown}
    assert shareable_environment({"launched_as": spec}) == {"launched_as": shown}


def test_a_launch_record_loses_its_directory_and_the_directories_in_its_command():
    launch = {
        "created": 1.0,
        "project": "p",
        "command": ["D:/venvs/example/Scripts/python.exe", "/srv/project/train.py", "lr=0.1"],
        "recorded_command": ["/opt/python/bin/python3", "train.py", "--token", HIDDEN],
        "cwd": "/srv/project",
        "backend": "rocm",
        "environment": {"kind": "pixi", "name": "rocm", "manifest": "/srv/project/pixi.toml"},
    }
    assert shareable_launch(launch) == {
        "created": 1.0,
        "project": "p",
        "command": ["python.exe", "train.py", "lr=0.1"],
        "recorded_command": ["python3", "train.py", "--token", REDACTED],
        "backend": "rocm",
        "environment": {"kind": "pixi", "name": "rocm"},
    }
    assert shareable_launch({"imported": True}) == {"imported": True}
    assert shareable_launch(None) == {} and shareable_launch(["cwd"]) == {}


# --- status.json -----------------------------------------------------------------

STATUS = {
    "state": "failed",
    "host": "lab-box-17",
    "pid": 4321,
    "supervisor_pid": 4320,
    "started_at": 1.0,
    "ended_at": 2.0,
    "exit_code": 1,
    "last_step": 3,
    "failure": {
        "type": "RuntimeError",
        "message": "boom",
        "stderr": 'File "/srv/project/train.py", line 3\n',
    },
}


def test_status_loses_the_host_the_process_ids_and_the_end_of_the_log():
    assert LOCAL_STATUS_KEYS == ("host", "pid", "supervisor_pid")
    assert shareable_status(STATUS) == {
        "state": "failed",
        "started_at": 1.0,
        "ended_at": 2.0,
        "exit_code": 1,
        "last_step": 3,
        "failure": {"type": "RuntimeError", "message": "boom"},
    }


def test_the_end_of_the_log_is_kept_only_when_asked_for():
    shown = shareable_status(STATUS, keep_log_excerpt=True)
    assert shown["failure"] == STATUS["failure"]
    assert not set(LOCAL_STATUS_KEYS) & set(shown), "the machine is left out either way"


@pytest.mark.parametrize("keep", [False, True])
def test_status_without_a_failure_or_of_an_unexpected_shape(keep):
    finished = {"state": "finished", "failure": None, "pid": 1}
    assert shareable_status(finished, keep_log_excerpt=keep) == {
        "state": "finished",
        "failure": None,
    }
    assert shareable_status({"failure": "boom"}, keep_log_excerpt=keep) == {"failure": "boom"}
    assert shareable_status(None, keep_log_excerpt=keep) == {}
    assert shareable_status(["host"], keep_log_excerpt=keep) == {}


# --- the rules never change the record they are given ----------------------------


@pytest.mark.parametrize(
    ("rule", "record"),
    [
        (shareable_argv, ARGV),
        (shareable_provenance, _provenance()),
        (shareable_environment, _provenance()["environment"]),
        (shareable_launch, {"command": list(ARGV), "cwd": "/srv", "environment": PIXI_ROCM}),
        (shareable_status, STATUS),
        (lambda status: shareable_status(status, keep_log_excerpt=True), STATUS),
    ],
    ids=["argv", "provenance", "environment", "launch", "status", "status with the log"],
)
def test_a_rule_returns_a_new_record_and_leaves_its_argument_alone(rule, record):
    before = copy.deepcopy(record)
    result = rule(record)
    assert record == before
    assert result is not record


# --- the two callers ---------------------------------------------------------------


def test_an_export_and_the_dashboard_share_the_same_fields(store, tmp_path):
    """One rule, two callers: a field must not be shown by one and hidden by the other."""
    testclient = pytest.importorskip("fastapi.testclient")
    from training_tracker.server.app import create_app
    from training_tracker.store.bundle import export_run

    run = tt.init(project="p", config={"lr": 0.1}, argv=[])
    run.log({"loss": 0.5}, step=0)
    run.finish()
    reader = RunReader(run.dir)
    atomic_write_json(reader.paths.provenance_json, {**reader.provenance(), **_provenance()})
    atomic_write_json(reader.paths.status_json, {**reader.status(), **STATUS})
    command = ["D:/venvs/example/Scripts/python.exe", "/srv/project/train.py", "--token", HIDDEN]
    environment = {"kind": "venv", "path": "D:/venvs/example"}
    launch = {"command": command, "cwd": "/srv/project", "environment": environment}
    atomic_write_json(reader.paths.launch_json, launch)

    with zipfile.ZipFile(export_run(reader, tmp_path)) as archive:
        exported = json.loads(archive.read("run/provenance.json"))
        exported_status = json.loads(archive.read("run/status.json"))
        exported_launch = json.loads(archive.read("run/launch.json"))
        assert not [name for name in archive.namelist() if HIDDEN.encode() in archive.read(name)]
    app = create_app(poll_interval=0.2)
    with testclient.TestClient(app, base_url="http://127.0.0.1") as client:
        detail = client.get(f"/api/runs/{reader.id}").json()
        rerun = client.get(f"/api/runs/{reader.id}/repro").json()["command"]
    shown, shown_status = detail["provenance"], detail["status"]

    shown_command = ["python.exe", "train.py", "--token", REDACTED]
    assert exported_launch == {"command": shown_command, "environment": {"kind": "venv"}}
    assert rerun[-len(shown_command) :] == shown_command

    for field in SHARED_PROVENANCE:
        if field != "environment":
            assert shown[field] == exported[field] == SHARED_PROVENANCE[field], field
    assert "local" not in shown and "local" not in exported
    # The one thing the API changes for display: a count in place of the package list.
    packages = exported["environment"].pop("packages")
    assert shown["environment"].pop("package_count") == len(packages) == 2
    assert shown["environment"] == exported["environment"]
    assert shown["environment"]["launched_as"] == {"kind": "venv", "name": "example"}

    # And the one thing an export leaves out that the dashboard shows: the end
    # of the log, because an export leaves out the log.
    assert "stderr" in shown_status["failure"] and "stderr" not in exported_status["failure"]
    del shown_status["failure"]["stderr"]
    assert shown_status == exported_status
    assert not set(LOCAL_STATUS_KEYS) & set(shown_status)


# --- the store on a shared machine -------------------------------------------------
#
# Directories inside the store are made by `private_mkdir`, which on POSIX
# creates them for their owner only. Windows has no permission bits, so there
# the tests can only see that the directory was asked for in that way.


def _made_privately(monkeypatch, module):
    """The directories `module` creates through `private_mkdir` from now on."""
    made = []
    private_mkdir = module.private_mkdir
    monkeypatch.setattr(
        module, "private_mkdir", lambda path: made.append(Path(path)) or private_mkdir(path)
    )
    return made


def _assert_owner_only(*directories):
    if os.name == "nt":
        return
    for directory in directories:
        assert stat.S_IMODE(directory.stat().st_mode) == 0o700, directory.name


def test_a_jsonl_writer_creates_its_directory_for_its_owner_only(tmp_path, monkeypatch):
    from training_tracker.store import writer

    made = _made_privately(monkeypatch, writer)
    target = tmp_path / "run" / "metrics" / "scalars.jsonl"
    JsonlWriter(target).write({"step": 0})
    assert made == [target.parent] and target.is_file()
    _assert_owner_only(target.parent, target.parent.parent)


def test_analysis_results_are_stored_in_directories_for_their_owner_only(tmp_path, monkeypatch):
    from training_tracker.store import analysis

    made = _made_privately(monkeypatch, analysis)
    run_dir = tmp_path / "run"
    analysis.save_result(run_dir, "attribution", "pictures", {}, images={"overlay-0": b"png"})
    images = run_dir / "artifacts" / "analysis" / "pictures"
    assert made == [images, run_dir / "analysis"]
    assert (images / "overlay-0.png").is_file() and (run_dir / "analysis").is_dir()
    _assert_owner_only(run_dir, run_dir / "artifacts", images.parent, images, run_dir / "analysis")


def test_the_index_is_created_in_a_store_for_its_owner_only(tmp_path, monkeypatch):
    from training_tracker.server import indexer

    made = _made_privately(monkeypatch, indexer)
    home = tmp_path / "fresh" / "store"
    index = indexer.Indexer(home)
    index.close()
    assert made == [home] and index.db_path.parent == home and index.db_path.is_file()
    _assert_owner_only(home, home.parent)


def test_onnx_export_creates_its_directory_for_its_owner_only(store, monkeypatch):
    torch = pytest.importorskip("torch")
    from training_tracker.torch import export

    made = _made_privately(monkeypatch, export)

    def stop(*args, **kwargs):
        raise RuntimeError("stopped before exporting")

    # The directory is made before the model is converted, which is all this needs.
    monkeypatch.setattr(torch.onnx, "export", stop)
    run = tt.init(project="p", argv=[])
    with pytest.raises(RuntimeError, match="stopped before exporting"):
        export.export_onnx(run, torch.nn.Linear(2, 1), torch.zeros(1, 2), name="onnx/model.onnx")
    run.finish()
    target = Path(run.paths.artifacts_dir) / "onnx"
    assert made == [target] and target.is_dir()
    _assert_owner_only(target)
