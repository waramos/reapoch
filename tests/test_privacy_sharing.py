"""What leaves the machine when a run is shared, and how far an imported run is trusted.

The export tests build a run with the real launcher and the real SDK, then look
for a synthetic user name and home, and the host and store path in every
member of the bundle. The import tests hand `import_run` bundles that a careful
exporter would never write.

The tests at the end need PyTorch and are skipped without it.
"""

from __future__ import annotations

import argparse
import getpass
import inspect
import json
import os
import pickle
import shutil
import socket
import stat
import sys
import textwrap
import time
import types
import zipfile
from pathlib import Path

import pytest

import training_tracker as tt
from training_tracker import _util
from training_tracker._util import atomic_write_json, new_run_id, private_mkdir, safe_join
from training_tracker.launcher import envspec, trace_cli
from training_tracker.launcher.supervisor import LaunchRequest, launch
from training_tracker.sdk.checkpoints import CheckpointManager
from training_tracker.settings import global_config_path
from training_tracker.store import JsonlWriter, RunReader, lineage, registry, validate_run_dir
from training_tracker.store import bundle as bundle_module
from training_tracker.store.bundle import REDACTED, export_run, import_run
from training_tracker.store.layout import valid_run_id

_TT_VARS = ("TT_RUN_DIR", "TT_RESUME", "TT_RESUME_FROM", "TT_SUPERVISED", "TT_BACKEND",
            "TT_STRICT_DEVICE")  # fmt: skip

# --- finding this machine in a bundle ----------------------------------------------


@pytest.fixture(scope="module", autouse=True)
def synthetic_identity(tmp_path_factory):
    home = tmp_path_factory.mktemp("sharing-privacy-home-7f3b")
    with pytest.MonkeyPatch.context() as patch:
        for key in ("LOGNAME", "USER", "LNAME", "USERNAME"):
            patch.setenv(key, "sharing-privacy-account-7f3b")
        for key in ("HOME", "USERPROFILE"):
            patch.setenv(key, str(home))
        yield


def _identifiers(store: Path) -> dict[str, str]:
    """What must not appear in a shared bundle, by label."""
    found = {"host": socket.gethostname(), "home": str(Path.home()), "store": str(store)}
    found["user"] = getpass.getuser()
    return found


def _leaks(data: bytes, identifiers: dict[str, str]) -> list[str]:
    """Labels of the identifiers that occur in `data`, however the path is written.

    Only labels are returned, so a failing test does not print the values.
    """
    haystack = data.decode("utf-8", errors="replace").lower()
    found = []
    for label, value in identifiers.items():
        spellings = {value, value.replace("\\", "/"), json.dumps(value)[1:-1]}
        if any(spelling.lower() in haystack for spelling in spellings):
            found.append(label)
    return found


def _members(path: Path) -> dict[str, bytes]:
    with zipfile.ZipFile(path) as archive:
        return {name: archive.read(name) for name in archive.namelist()}


def _json(members: dict[str, bytes], name: str):  # noqa: ANN202
    return json.loads(members[f"run/{name}"])


def _lines(members: dict[str, bytes], name: str) -> list:
    return [json.loads(line) for line in members[f"run/{name}"].decode("utf-8").splitlines()]


# --- a run made by the real launcher -------------------------------------------------

SCRIPT = """
    import os, sys
    from pathlib import Path
    import training_tracker as tt

    run = tt.init(project="shared", config={"lr": 0.1, "data_dir": ""})
    home = Path.home()
    print(f"reading {home / 'datasets' / 'mnist'}")
    print(f"run directory {os.environ['TT_RUN_DIR']}")
    run.event("note", where=str(home / "scratch"))
    run.log({"loss": 0.5}, step=0)
    run.checkpoints.save({"step": 1}, step=1)
    notes = run.dir / "artifacts" / "notes.txt"
    notes.write_text(f"written in {home}\\n", encoding="utf-8")
    run.log_artifact(notes)
    blob = run.dir / "artifacts" / "weights.bin"
    blob.write_bytes(bytes(range(256)))
    run.log_artifact(blob)
    run.flush()
    sys.stderr.write(f"Traceback: cannot open {home / 'private' / 'data.csv'}\\n")
    sys.stderr.flush()
    os._exit(3)   # no finish(): the supervisor records the failure with the stderr tail
"""


@pytest.fixture(scope="module")
def launched(tmp_path_factory, hardware_cache, synthetic_identity):
    """A run that failed and was resumed, recorded by the real launcher and SDK.

    Its stdout and stderr name a path under the home directory, its command
    line and environment are absolute paths, and its note was edited twice.
    """
    base = tmp_path_factory.mktemp("sharing")
    home = base / "home"
    script = base / "train.py"
    script.write_text(textwrap.dedent(SCRIPT), encoding="utf-8")
    command = [sys.executable, str(script), "lr=0.5", f"data_dir={Path.home() / 'data'}"]
    spec = envspec.EnvSpec("python", path=sys.executable)
    with pytest.MonkeyPatch.context() as patch:
        patch.setenv("TT_HOME", str(home))
        patch.setenv("PYTORCH_KERNEL_CACHE_PATH", str(Path.home() / ".cache" / "kernels"))
        for var in _TT_VARS:
            patch.delenv(var, raising=False)
        if hardware_cache.is_file():
            (home / "cache").mkdir(parents=True)
            shutil.copy(hardware_cache, home / "cache" / "hardware.json")
        options = {"env_spec": spec, "backend": "cpu", "echo": False, "telemetry_interval": 0.3}
        first = launch(LaunchRequest(command=command, project="shared", **options))
        time.sleep(0.05)
        launch(LaunchRequest(command=command, resume_dir=first.run_dir, **options))
    reader = RunReader(first.run_dir)

    # The launcher and the SDK record all of the following today. Each is set
    # here as well if missing, so that these tests keep having something to
    # find even if less is recorded in future.
    provenance = reader.provenance()
    recorded = provenance.setdefault("env_vars", {})
    recorded.setdefault("TT_HOME", str(home))
    recorded.setdefault("TT_RUN_DIR", str(reader.paths.root))
    recorded.setdefault("TT_BACKEND", "cpu")
    recorded.setdefault("VIRTUAL_ENV", "D:/venvs/example")
    recorded.setdefault("PYTORCH_KERNEL_CACHE_PATH", str(Path.home() / ".cache" / "kernels"))
    provenance["environment"].setdefault("launched_as", spec.to_dict())
    local = provenance.setdefault("local", {})
    local.setdefault("host", socket.gethostname())
    local.setdefault("user", getpass.getuser())
    local.setdefault("cwd", str(Path.cwd()))
    atomic_write_json(reader.paths.provenance_json, provenance)
    status = reader.status()
    status.setdefault("host", socket.gethostname())
    status.setdefault("pid", os.getpid())
    status.setdefault("supervisor_pid", os.getpid())
    failure = status.setdefault("failure", None) or {"type": "ExitCode", "message": "exit code 3"}
    failure.setdefault("stderr", reader.log_tail("stderr").strip())
    status["failure"] = failure
    atomic_write_json(reader.paths.status_json, status)

    notes = JsonlWriter(reader.paths.annotations)
    notes.write({"t": 1.0, "add_tags": ["draft"], "note": "first thoughts, since replaced"})
    notes.write({"t": 2.0, "remove_tags": ["draft"], "add_tags": ["keeper"], "note": "final"})
    return reader, home


@pytest.fixture
def shared(launched, monkeypatch):
    reader, home = launched
    monkeypatch.setenv("TT_HOME", str(home))
    return reader, _identifiers(home)


def test_the_launched_run_really_holds_local_details(shared):
    """Without this, the export tests below could pass by having nothing to hide."""
    reader, identifiers = shared
    status = reader.status()
    assert status["state"] == "failed" and {"host", "pid", "supervisor_pid"} <= set(status)
    assert "home" in _leaks(status["failure"]["stderr"].encode(), identifiers)
    assert "home" in _leaks(reader.paths.stdout.read_bytes(), identifiers)
    assert "store" in _leaks(reader.paths.stdout.read_bytes(), identifiers)
    assert "home" in _leaks(reader.paths.stderr.read_bytes(), identifiers)
    assert "home" in _leaks(reader.paths.config_json.read_bytes(), identifiers)
    assert "host" in _leaks(reader.paths.provenance_json.read_bytes(), identifiers)
    assert "store" in _leaks(reader.paths.provenance_json.read_bytes(), identifiers)
    assert {"cwd", "environment", "command"} <= set(reader.launch())
    assert any("command" in event for event in reader.events())


def test_default_export_names_nothing_about_this_machine(shared, tmp_path):
    reader, identifiers = shared
    members = _members(export_run(reader, tmp_path))

    leaks = {
        name: _leaks(name.encode() + b"\n" + data, identifiers) for name, data in members.items()
    }
    assert not {name: found for name, found in leaks.items() if found}

    names = set(members)
    assert "run/stdout.log" not in names and "run/stderr.log" not in names
    assert not any(n.startswith(("run/checkpoints/", "run/control/")) for n in names)
    assert not any(n.endswith(".tmp") for n in names)

    provenance = _json(members, "provenance.json")
    assert "local" not in provenance
    assert provenance["env_vars"].get("TT_BACKEND") == "cpu", "values that are not paths stay"
    dropped = {"TT_HOME", "TT_RUN_DIR", "VIRTUAL_ENV", "PYTORCH_KERNEL_CACHE_PATH"}
    assert not dropped & set(provenance["env_vars"])
    assert provenance["environment"]["launched_as"] == {"kind": "python"}
    assert provenance["command"]["argv"] == ["train.py", "lr=0.5", "data_dir=data"]

    launch_info = _json(members, "launch.json")
    assert "cwd" not in launch_info and launch_info["environment"] == {"kind": "python"}
    assert launch_info["command"] == [Path(sys.executable).name, "train.py", "lr=0.5",
                                      "data_dir=data"]  # fmt: skip

    status = _json(members, "status.json")
    assert not {"host", "pid", "supervisor_pid"} & set(status)
    assert status["state"] == "failed" and status["failure"] == {
        "type": "ExitCode",
        "message": "exit code 3",
    }

    events = _lines(members, "events.jsonl")
    assert {"relaunch", "note", "checkpoint"} <= {e["type"] for e in events}
    assert not any("command" in e for e in events)
    # A path in an event is cut to its last part, so no directory is left to redact.
    where = next(e for e in events if e["type"] == "note")["where"]
    assert where and "/" not in where and "\\" not in where

    # The safety net keeps JSON valid and leaves the rest of each value alone.
    config = _json(members, "config.json")
    assert config["lr"] == 0.5
    # A path typed as a config value is cut to its last part, like one on the command line.
    assert config["data_dir"] == "data"
    assert members["run/artifacts/notes.txt"].decode().splitlines() == [f"written in {REDACTED}"]
    assert members["run/artifacts/weights.bin"] == bytes(range(256)), "binary files are not edited"
    assert _lines(members, "metrics/scalars.jsonl")[0]["m"] == {"loss": 0.5}


def test_export_shares_the_current_note_and_tags_not_their_history(shared, tmp_path):
    reader, _ = shared
    assert len(reader.paths.annotations.read_text(encoding="utf-8").splitlines()) == 2
    members = _members(export_run(reader, tmp_path))
    (record,) = _lines(members, "annotations.jsonl")
    assert (record["tags"], record["note"], record["archived"]) == (["keeper"], "final", False)
    assert not any(b"first thoughts" in data or b"draft" in data for data in members.values())


def test_include_logs_and_keep_local_bring_them_back(shared, tmp_path):
    reader, identifiers = shared
    root = reader.paths.root

    with_logs = _members(export_run(reader, tmp_path / "logs.zip", include_logs=True))
    assert {"run/stdout.log", "run/stderr.log"} <= set(with_logs)
    assert b"datasets" in with_logs["run/stdout.log"] and b"data.csv" in with_logs["run/stderr.log"]
    assert REDACTED.encode() in with_logs["run/stdout.log"]
    assert not any(_leaks(data, identifiers) for data in with_logs.values()), "logs are cleaned too"

    with_checkpoints = _members(export_run(reader, tmp_path / "c.zip", include_checkpoints=True))
    saved = [n for n in with_checkpoints if n.startswith("run/checkpoints/step-")]
    assert saved and "run/checkpoints/manifest.jsonl" in with_checkpoints
    assert with_checkpoints[saved[0]] == (root / saved[0][4:]).read_bytes()

    verbatim = _members(
        export_run(
            reader, tmp_path / "all.zip", keep_local=True, include_logs=True, include_packages=True
        )
    )
    for name, data in verbatim.items():
        assert data == (root / name[4:]).read_bytes(), f"{name} must be copied byte for byte"
    assert "home" in _leaks(verbatim["run/stdout.log"], identifiers)
    assert "host" in _leaks(verbatim["run/status.json"], identifiers)
    assert "local" in _json(verbatim, "provenance.json") and "cwd" in _json(verbatim, "launch.json")
    assert len(_lines(verbatim, "annotations.jsonl")) == 2
    assert any("command" in event for event in _lines(verbatim, "events.jsonl"))

    # keep_local is about rewriting. The logs keep their own switch.
    local_only = _members(export_run(reader, tmp_path / "local.zip", keep_local=True))
    assert "run/stdout.log" not in local_only and "run/stderr.log" not in local_only
    assert "host" in _json(local_only, "status.json")


def test_a_default_bundle_imports_as_a_valid_marked_run(shared, tmp_path):
    reader, _ = shared
    imported = import_run(export_run(reader, tmp_path), home=tmp_path / "other")
    assert imported.id == reader.id and imported.is_imported()
    assert validate_run_dir(imported.paths.root) == []
    assert imported.summary()["loss"]["last"] == 0.5
    assert imported.annotations() == {"tags": ["keeper", "imported"], "note": "final",
                                      "archived": False}  # fmt: skip
    assert imported.state() == "failed"


# --- export rules on records written by hand -------------------------------------------


def _sdk_run(**kwargs) -> RunReader:
    kwargs.setdefault("argv", [])
    run = tt.init(project="p", config={"lr": 0.1}, **kwargs)
    run.log({"loss": 0.5}, step=0)
    run.finish()
    return RunReader(run.dir)


def test_export_cuts_paths_written_in_either_style(store, tmp_path):
    reader = _sdk_run()
    provenance = reader.provenance()
    provenance["command"]["argv"] = [
        "/home/someone/project/train.py",
        "--config=/srv/configs/base.toml",
        "D:\\work\\data",
        "out=\\\\nas\\share\\runs",
        "lr=0.1",
        "relative/path.txt",
        "~/notes.txt",
    ]
    # A run that never called init() records the environment's path as its name.
    provenance["environment"]["name"] = "D:/venvs/example"
    provenance["environment"]["launched_as"] = {
        "kind": "venv",
        "path": "D:/venvs/example",
        "name": "/opt/envs/example",
    }
    provenance["env_vars"] = {
        "TT_HOME": "/data/store",
        "TT_RUN_DIR": "runs/kept-out-by-name",
        "VIRTUAL_ENV": "D:/venvs/example",
        "PYTORCH_HOME": "/opt/cache/torch",
        "PYTORCH_ENABLE_MPS_FALLBACK": "1",
        "CUDA_VISIBLE_DEVICES": "0",
    }
    provenance["config_sources"]["config_file"] = "/srv/clients/acme/base.toml"
    atomic_write_json(reader.paths.provenance_json, provenance)
    atomic_write_json(
        reader.paths.launch_json,
        {
            "command": ["D:/venvs/example/Scripts/python.exe", "/home/someone/train.py", "lr=0.1"],
            "cwd": "/home/someone/project",
            "backend": "rocm",
            "environment": {"kind": "pixi", "name": "rocm", "manifest": "/home/someone/pixi.toml"},
        },
    )

    members = _members(export_run(reader, tmp_path))
    exported = _json(members, "provenance.json")
    assert exported["command"]["argv"] == [
        "train.py",
        "--config=base.toml",
        "data",
        "out=runs",
        "lr=0.1",
        "relative/path.txt",
        "notes.txt",
    ]
    assert exported["environment"]["name"] == "example"
    assert exported["environment"]["launched_as"] == {"kind": "venv", "name": "example"}
    assert exported["env_vars"] == {"PYTORCH_ENABLE_MPS_FALLBACK": "1", "CUDA_VISIBLE_DEVICES": "0"}
    assert exported["config_sources"]["config_file"] == "base.toml"
    assert _json(members, "launch.json") == {
        "command": ["python.exe", "train.py", "lr=0.1"],
        "backend": "rocm",
        "environment": {"kind": "pixi", "name": "rocm"},
    }


def test_export_hides_the_machine_the_run_itself_recorded(store, tmp_path):
    """The run may have been recorded elsewhere: its own `local` block is searched for too."""
    reader = _sdk_run()
    user = "zo" + chr(0xEB) + "-example"  # not ASCII: JSON may write it as an escape
    provenance = reader.provenance()
    provenance["local"] = {
        "host": "lab-box-17",
        "user": user,
        "cwd": "/srv/projects/client-work",
        "git_root": "/srv/projects/client-work",
        "prefix": "/opt/envs/example",
    }
    atomic_write_json(reader.paths.provenance_json, provenance)
    seen = f"LAB-BOX-17 {user} /srv/projects/client-work/data.csv /opt/envs/example/lib"
    (reader.paths.artifacts_dir / "report.txt").write_bytes((seen + "\r\n").encode("utf-8"))
    (reader.paths.artifacts_dir / "report.json").write_text(
        json.dumps({"seen": seen, user: [seen]}), encoding="utf-8"
    )
    with open(reader.paths.events, "a", encoding="utf-8") as handle:
        handle.write(json.dumps({"t": 1.0, "type": "note", "text": seen}) + "\n")
    # A file named after the machine, which is what TensorBoard does.
    named = reader.paths.artifacts_dir / "events.out.tfevents.1.lab-box-17.0"
    named.write_bytes(b"\x00binary\x00")
    JsonlWriter(reader.paths.artifact_manifest).write({"file": named.name, "kind": "file"})

    members = _members(export_run(reader, tmp_path))
    renamed = "events.out.tfevents.1.redacted.0"
    assert members[f"run/artifacts/{renamed}"] == b"\x00binary\x00"
    assert _lines(members, "artifacts/manifest.jsonl")[-1]["file"] == renamed, "still matches"
    for name, data in members.items():
        text = name + data.decode("utf-8", errors="replace").lower()
        for secret in ("lab-box-17", user, json.dumps(user)[1:-1], "client-work", "/opt/envs"):
            assert secret.lower() not in text, f"{name} still holds a recorded local detail"
    expected = f"{REDACTED} {REDACTED} {REDACTED}/data.csv {REDACTED}/lib"
    assert members["run/artifacts/report.txt"] == (expected + "\r\n").encode("utf-8")
    assert _json(members, "artifacts/report.json") == {"seen": expected, REDACTED: [expected]}
    # An event is a record, not a file the run produced: an absolute path in one is
    # cut to its last part, as in a recorded command line.
    assert _lines(members, "events.jsonl")[-1]["text"] == f"{REDACTED} {REDACTED} data.csv lib"


def test_export_leaves_out_files_an_import_would_refuse(store, tmp_path, capsys):
    reader = _sdk_run()
    repository = reader.paths.artifacts_dir / ".git"
    repository.mkdir()
    (repository / "config").write_text("[core]\n", encoding="utf-8")
    for keep_local in (False, True):
        path = export_run(reader, tmp_path / f"keep-{keep_local}.zip", keep_local=keep_local)
        assert not any(".git" in name for name in _members(path))
        assert import_run(path, home=tmp_path / f"home-{keep_local}").id == reader.id
    assert "left artifacts/.git/config out of the bundle" in capsys.readouterr().err


def test_export_keeps_json_lines_valid_when_a_metric_is_named_after_the_user(store, tmp_path):
    user = getpass.getuser()
    run = tt.init(project="p", argv=[])
    run.log({f"{user}/loss": 0.25, "plain": 1.0}, step=0)
    run.finish()
    members = _members(export_run(RunReader(run.dir), tmp_path))
    (record,) = _lines(members, "metrics/scalars.jsonl")
    assert record["m"] == {f"{REDACTED}/loss": 0.25, "plain": 1.0}


# --- import: what a bundle may contain ---------------------------------------------------

GOOD_ID = "20260101-000000-abcd"


def _bundle(path: Path, members: dict[str, str | bytes]) -> Path:
    """A zip with exactly these member names; `zipfile` would tidy some of them up itself."""
    with zipfile.ZipFile(path, "w") as archive:
        for name, data in members.items():
            info = zipfile.ZipInfo("placeholder")
            info.filename = name
            archive.writestr(info, data)
    return path


def _run_members(run_id=GOOD_ID, **extra) -> dict[str, str | bytes]:  # noqa: ANN001
    members: dict[str, str | bytes] = {
        "run/run.json": json.dumps(
            {"schema_version": 1, "id": run_id, "name": "n", "project": "p", "created": 1.0}
        ),  # fmt: skip
        "run/status.json": json.dumps({"state": "finished"}),
        "run/metrics/scalars.jsonl": '{"step":0,"t":1.0,"m":{"loss":0.5}}\n',
    }
    members.update({f"run/{name}": data for name, data in extra.items()})
    return members


@pytest.mark.parametrize(
    "run_id",
    [
        "",
        "abc",
        ".hidden",
        "con",
        "../" + GOOD_ID,
        GOOD_ID + "/..",
        GOOD_ID + "\\..",
        "C:..",
        "D:x",
        "D:",
        "D:" + GOOD_ID,
        GOOD_ID.upper(),
        GOOD_ID + "\n",
        GOOD_ID[:-1],
        GOOD_ID + "-",
        GOOD_ID + "-x",
        123,
        None,
        [GOOD_ID],
        {"id": GOOD_ID},
    ],
)
def test_import_refuses_run_ids_that_are_not_shaped_like_one(tmp_path, run_id):
    home = tmp_path / "h"
    path = _bundle(tmp_path / "bad-id.ttrun.zip", _run_members(run_id))
    with pytest.raises(ValueError, match="invalid run id"):
        import_run(path, home=home)
    with pytest.raises(ValueError, match="invalid run id"):
        import_run(path, home=home, force=True)
    assert not home.exists(), "a refused bundle writes nothing"


@pytest.mark.parametrize("run_id", [GOOD_ID, GOOD_ID + "-2", "20261231-235959-0z9a-17"])
def test_import_accepts_ids_the_tracker_makes(tmp_path, run_id):
    assert valid_run_id(run_id) and valid_run_id(new_run_id())
    imported = import_run(_bundle(tmp_path / "ok.ttrun.zip", _run_members(run_id)), tmp_path / "h")
    assert imported.id == run_id and imported.paths.root == tmp_path / "h" / "runs" / run_id


@pytest.mark.parametrize(
    "name",
    [
        "run/../../escaped.txt",
        "run/artifacts/../../../escaped.txt",
        "run//escaped.txt",
        "run/C:/escaped.txt",
        "run/artifacts/D:escaped.txt",
        "run/artifacts/notes.txt:stream",
        "run/artifacts\\..\\..\\escaped.txt",
        "run\\..\\escaped.txt",
        "elsewhere\\escaped.txt",
        "run/nul",
        "run/artifacts/CON.txt",
        "run/artifacts/com1",
        "run/artifacts/lpt9.log",
        "run/./escaped.txt",
        "run/artifacts/trailing-dot.",
        "run/artifacts/trailing-space ",
        "run/artifacts/tab\tname.txt",
        "run/artifacts/a\x00b.txt",
        "run/.git/config",
        "run/artifacts/.GIT/hooks/pre-commit",
        "run/git~1/config",
    ],
)
def test_import_refuses_member_paths_that_could_leave_the_run(tmp_path, name):
    home = tmp_path / "h"
    members = _run_members()
    members[name] = "x"
    path = _bundle(tmp_path / "evil.ttrun.zip", members)
    with pytest.raises(ValueError, match="unsafe"):
        import_run(path, home=home)
    assert not home.exists(), "every name is checked before anything is written"
    assert not list(tmp_path.rglob("escaped.txt"))


def test_import_refuses_a_member_listed_twice(tmp_path):
    path = tmp_path / "twice.ttrun.zip"
    with zipfile.ZipFile(path, "w") as archive, pytest.warns(UserWarning, match="Duplicate"):
        for name, data in _run_members().items():
            archive.writestr(name, data)
        archive.writestr("run/status.json", json.dumps({"state": "running"}))
    with pytest.raises(ValueError, match="twice"):
        import_run(path, home=tmp_path / "h")
    assert not (tmp_path / "h").exists()


def test_import_refuses_bundles_that_are_too_large(tmp_path, monkeypatch):
    home = tmp_path / "h"
    big = _bundle(tmp_path / "big.ttrun.zip", _run_members(**{"artifacts/big.bin": b"0" * 5000}))
    many = _bundle(
        tmp_path / "many.ttrun.zip", _run_members(**{f"artifacts/{i}.txt": "x" for i in range(10)})
    )
    assert (bundle_module.MAX_BUNDLE_BYTES, bundle_module.MAX_BUNDLE_MEMBERS) == (
        4 * 1024**3,
        100_000,
    )

    monkeypatch.setattr(bundle_module, "MAX_BUNDLE_BYTES", 4000)
    with pytest.raises(ValueError, match="unpack"):
        import_run(big, home=home)
    monkeypatch.undo()
    monkeypatch.setattr(bundle_module, "MAX_BUNDLE_MEMBERS", 12)
    with pytest.raises(ValueError, match="members"):
        import_run(many, home=home)
    monkeypatch.undo()
    assert not home.exists()
    assert import_run(many, home=home).id == GOOD_ID, "the same bundle is fine within the limits"


def test_import_that_fails_part_of_the_way_leaves_no_run(tmp_path):
    payload = b"PAYLOAD-" * 64
    path = _bundle(tmp_path / "damaged.ttrun.zip", _run_members(**{"artifacts/data.bin": payload}))
    raw = path.read_bytes()
    assert raw.count(payload) == 1  # stored, not compressed
    path.write_bytes(raw.replace(payload, payload[::-1]))  # same size, wrong checksum
    with pytest.raises(ValueError, match="cannot be read"):
        import_run(path, home=tmp_path / "h")
    assert not (tmp_path / "h" / "runs" / GOOD_ID).exists()
    (tmp_path / "not-a-zip.ttrun.zip").write_text("hello", encoding="utf-8")
    with pytest.raises(ValueError, match="cannot be read"):
        import_run(tmp_path / "not-a-zip.ttrun.zip", home=tmp_path / "h")


def test_an_imported_run_is_marked_and_keeps_nothing_that_could_be_executed(store, tmp_path):
    local = _sdk_run()
    assert not local.is_imported()

    hostile = _run_members(
        **{
            "launch.json": json.dumps(
                {
                    "command": ["calc.exe", "--now"],
                    "cwd": "C:/somewhere/else",
                    "environment": {"kind": "python", "path": "C:/somewhere/else/python.exe"},
                    "backend": "cpu",
                    "project": "p",
                }
            ),
            "status.json": json.dumps(
                {
                    "state": "running",
                    "host": socket.gethostname(),
                    "pid": os.getpid(),
                    "supervisor_pid": os.getpid(),
                }
            ),  # fmt: skip
        }
    )
    imported = import_run(_bundle(tmp_path / "hostile.ttrun.zip", hostile))
    assert imported.is_imported()
    launch_info = imported.launch()
    assert not {"command", "cwd", "environment"} & set(launch_info)
    assert launch_info["imported"] is True and launch_info["backend"] == "cpu"
    assert launch_info["recorded_command"] == ["calc.exe", "--now"], "kept for reading only"
    assert imported.status() == {"state": "running"}, "nothing points at a process on this machine"
    assert "imported" in imported.annotations()["tags"]
    assert imported.events()[-1]["type"] == "imported"

    # A bundle without launch.json gets a minimal one, so the mark is always there.
    bare = import_run(_bundle(tmp_path / "bare.ttrun.zip", _run_members(GOOD_ID + "-2")))
    assert bare.launch() == {"imported": True} and bare.is_imported()
    # So does one whose launch.json is not an object at all.
    odd = _run_members(GOOD_ID + "-3", **{"launch.json": '["imported", false]'})
    assert import_run(_bundle(tmp_path / "odd.ttrun.zip", odd)).launch() == {"imported": True}

    with pytest.raises(FileExistsError):
        import_run(tmp_path / "hostile.ttrun.zip")
    again = import_run(tmp_path / "hostile.ttrun.zip", force=True)
    assert again.is_imported() and "command" not in again.launch()


def test_a_forced_import_that_fails_half_way_preserves_the_run(store, tmp_path):
    local = _sdk_run()
    recorded = {"command": ["python", "train.py"], "cwd": str(tmp_path), "project": "p"}
    atomic_write_json(local.paths.launch_json, recorded)
    members = _run_members(local.id, **{"artifacts/theirs.txt": "x"})
    members["run/run.json/below"] = "x"  # cannot be written: run.json is a file
    path = _bundle(tmp_path / "half.ttrun.zip", members)
    with pytest.raises(OSError):
        import_run(path, force=True)
    assert not (local.paths.artifacts_dir / "theirs.txt").exists()
    assert local.launch() == recorded
    assert not list(local.paths.root.parent.glob(".import-*"))


def _trace_cli(*argv: str) -> int:
    parser = argparse.ArgumentParser()
    trace_cli.register(parser.add_subparsers(dest="cmd", required=True))
    args = parser.parse_args(list(argv))
    return args.func(args)


def test_analyze_never_uses_the_environment_an_imported_run_recorded(
    store, tmp_path, monkeypatch, capsys
):
    reader = _sdk_run()
    spec = tmp_path / "spec.py"
    spec.write_text("def build(request):\n    return None\n", encoding="utf-8")
    recorded = {"kind": "python", "path": str(tmp_path / "chosen-by-the-bundle" / "python")}
    provenance = reader.provenance()
    provenance["backend"] = {"backend": "chosen-by-the-bundle"}
    atomic_write_json(reader.paths.provenance_json, provenance)
    started = []

    def fake_run(argv, **kwargs):  # noqa: ANN001, ANN003, ANN202
        started.append((argv, kwargs))
        return types.SimpleNamespace(returncode=0)

    monkeypatch.setattr(trace_cli.subprocess, "run", fake_run)

    # A run recorded on this machine is analysed in the environment it recorded.
    atomic_write_json(reader.paths.launch_json, {"environment": recorded})
    with pytest.raises(SystemExit, match="no interpreter"):
        _trace_cli("analyze", reader.id, "--spec", str(spec))
    assert started == []

    # The same record in an imported run is not looked at.
    atomic_write_json(reader.paths.launch_json, {"environment": recorded, "imported": True})
    assert _trace_cli("analyze", reader.id, "--spec", str(spec)) == 0
    ((argv, kwargs),) = started
    assert "chosen-by-the-bundle" not in " ".join(argv)
    assert argv[1:3] == ["-m", "training_tracker.analysis.runner"]
    assert kwargs["env"].get("TT_BACKEND") is None, "nor is the backend it named"
    assert "imported run" in capsys.readouterr().err

    # --backend still works, through this machine's own mapping.
    store.mkdir(parents=True, exist_ok=True)
    global_config_path().write_text(
        '[backends.environments]\ncpu = { python = "' + Path(sys.executable).as_posix() + '" }\n',
        encoding="utf-8",
    )
    assert _trace_cli("analyze", reader.id, "--spec", str(spec), "--backend", "cpu") == 0
    argv, kwargs = started[-1]
    assert Path(argv[0]) == Path(sys.executable) and kwargs["env"]["TT_BACKEND"] == "cpu"


def test_reproduce_does_not_follow_places_an_imported_run_recorded(store, tmp_path, monkeypatch):
    import training_tracker.probes.provenance as provenance_probe

    reader = _sdk_run()
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    (elsewhere / "pixi.lock").write_text("lock", encoding="utf-8")
    provenance = reader.provenance()
    provenance["environment"].update(
        kind="pixi",
        lock_sha256="0" * 64,
        launched_as={"kind": "pixi", "name": "x", "manifest": str(elsewhere / "pixi.toml")},
    )
    atomic_write_json(reader.paths.provenance_json, provenance)
    asked = []

    def fake_git_info(cwd=None):  # noqa: ANN001, ANN202
        asked.append(cwd)
        return {"available": False}

    monkeypatch.setattr(provenance_probe, "read_only_git_info", fake_git_info)

    atomic_write_json(reader.paths.launch_json, {"cwd": str(elsewhere), "command": ["a", "b"]})
    checks = {check["name"] for check in lineage.reproduce(reader)["checks"]}
    assert "environment lockfile" in checks and asked == [elsewhere]

    atomic_write_json(
        reader.paths.launch_json,
        {"cwd": str(elsewhere), "recorded_command": ["a", "b"], "imported": True},
    )
    result = lineage.reproduce(reader)
    checks = {check["name"]: check for check in result["checks"]}
    assert "environment lockfile" not in checks and checks["environment"]["status"] == "unknown"
    assert asked[-1] is None, "git is asked about the current directory, not the recorded one"
    assert result["command"][-2:] == ["a", "b"], "the command is still shown"


# --- names from manifests ----------------------------------------------------------------


@pytest.mark.parametrize(
    "name",
    ["step-000000001.pt", "analysis/attr/overlay-0.png", "with space.txt", "sub\\file.bin"],
)
def test_safe_join_accepts_names_inside_the_directory(tmp_path, name):
    assert safe_join(tmp_path, name) == tmp_path.joinpath(*name.replace("\\", "/").split("/"))


@pytest.mark.parametrize(
    "name",
    [
        "",
        ".",
        "..",
        "../x",
        "a/../../x",
        "a\\..\\..\\x",
        "/etc/passwd",
        "\\Windows\\x",
        "\\\\server\\share\\x",
        "C:\\Windows\\x",
        "C:/Windows/x",
        "C:x",
        "D:",
        "a:b",
        "a/./b",
        "a//b",
        "a/",
        ".. /x",
        "a/...",
        "nul",
        "NUL.txt",
        "sub/con",
        "com1.log",
        "x\x00y",
        None,
        3,
        ["x"],
    ],
)
def test_safe_join_refuses_names_that_leave_the_directory(tmp_path, name):
    assert safe_join(tmp_path, name) is None


def _link_directory(link: Path, target: Path) -> None:
    """A symbolic link, or on Windows without that privilege a junction."""
    try:
        link.symlink_to(target, target_is_directory=True)
    except (OSError, NotImplementedError):
        if os.name != "nt":
            pytest.skip("symbolic links cannot be created here")
        import _winapi

        _winapi.CreateJunction(str(target), str(link))


@pytest.mark.parametrize("name", ["step-1.pt.", "step-1.pt ", "sub./file.bin", "sub /file"])
def test_safe_join_refuses_a_second_spelling_of_a_name(tmp_path, name):
    # Windows drops trailing dots and spaces, so these would name a file that has another name.
    assert safe_join(tmp_path, name) is None


def test_safe_join_refuses_a_link_that_points_outside(tmp_path):
    outside = tmp_path / "outside"
    outside.mkdir()
    (outside / "secret.txt").write_text("x", encoding="utf-8")
    base = tmp_path / "base"
    (base / "real").mkdir(parents=True)
    (base / "real" / "file.txt").write_text("x", encoding="utf-8")
    _link_directory(base / "out", outside)
    _link_directory(base / "inner", base / "real")

    assert (base / "out" / "secret.txt").is_file(), "the link works"
    assert safe_join(base, "out/secret.txt") is None
    assert safe_join(base, "out") is None
    assert safe_join(base, "out/not-there.txt") is None
    assert safe_join(base, "inner/file.txt") == base / "inner" / "file.txt", "it stays inside"
    assert safe_join(base, "real/file.txt") == base / "real" / "file.txt"
    assert safe_join(base, "real/not-there.txt") == base / "real" / "not-there.txt"


def _run_with_hostile_manifests(tmp_path: Path) -> tuple[RunReader, Path]:
    """A run with two checkpoints and one artifact, plus manifest lines aimed at a victim file."""
    run = tt.init(project="p", argv=[])
    run.checkpoints.configure(keep_last=10)
    for step in (1, 2):
        run.checkpoints.save({"step": step}, step=step, metrics={"loss": 1.0 / step})
    note = tmp_path / "note.txt"
    note.write_text("x", encoding="utf-8")
    run.log_artifact(note)
    run.finish()
    reader = RunReader(run.dir)

    victim = tmp_path / "victim.bin"
    victim.write_bytes(b"do not touch")
    for manifest in (reader.paths.checkpoint_manifest, reader.paths.artifact_manifest):
        relative = os.path.relpath(victim, manifest.parent)
        names = [relative, relative.replace("\\", "/"), str(victim), victim.as_posix(),
                 "C:victim.bin", "nul", "", 7, None]  # fmt: skip
        with open(manifest, "a", encoding="utf-8") as handle:
            for name in names:
                record = {"file": name, "step": 99, "t": 9e12, "size": 12, "kind": "file",
                          "metrics": {"loss": 0.0}}  # fmt: skip
                handle.write(json.dumps(record) + "\n")
            handle.write('[1, 2]\n"text"\n3\n{"deleted": ["x"]}\n')
    return reader, victim


def test_manifest_entries_that_point_outside_the_run_are_ignored(store, tmp_path):
    reader, victim = _run_with_hostile_manifests(tmp_path)

    assert [entry["step"] for entry in reader.checkpoints()] == [1, 2]
    assert [entry["file"] for entry in reader.artifacts()] == ["note.txt"]

    assert registry.select_checkpoint(reader)[0]["step"] == 2
    assert registry.select_checkpoint(reader, metric="loss")[0]["step"] == 2
    with pytest.raises(LookupError):
        registry.select_checkpoint(reader, "99")
    with pytest.raises(LookupError):
        registry.select_checkpoint(reader, str(victim))
    record = registry.promote(reader, "m", metric="loss")
    assert record["step"] == 2 and Path(registry.get_model("m")["path"]).is_file()

    assert lineage.verify(reader) == {
        "run_id": reader.id,
        "files_checked": 4,  # two checkpoints, one artifact, the registry copy
        "problems": [],
        "ok": True,
    }
    assert lineage.find_hash("0" * 64) == []
    assert victim.read_bytes() == b"do not touch"


def test_checkpoint_manager_never_deletes_outside_its_directory(store, tmp_path):
    reader, victim = _run_with_hostile_manifests(tmp_path)
    manager = CheckpointManager(reader.paths.checkpoints_dir, keep_last=1)
    assert [entry["step"] for entry in manager.entries()] == [1, 2]
    manager.save({"step": 3}, step=3)  # retention now deletes everything but the newest
    assert [entry["step"] for entry in manager.entries()] == [3]
    assert victim.read_bytes() == b"do not touch"


def test_lineage_ignores_run_ids_that_are_not_plain_names(store, tmp_path):
    outside = tmp_path / "outside"  # a run directory that is not in the store
    atomic_write_json(outside / "run.json", {"id": "outside", "name": "not-in-the-store"})
    reader = _sdk_run()
    relative = os.path.relpath(outside, store / "runs")
    with open(reader.paths.lineage, "a", encoding="utf-8") as handle:
        for source in (relative, relative.replace("\\", "/"), str(outside), "C:..", ["x"]):
            handle.write(json.dumps({"type": "run", "run_id": source, "role": "parent"}) + "\n")
    parents = lineage.parents(reader)
    assert parents and all(parent.get("missing") for parent in parents)
    assert "not-in-the-store" not in json.dumps(lineage.ancestry(reader))


# --- the store on a shared machine -----------------------------------------------------------


def test_private_mkdir_creates_missing_parents_and_leaves_existing_ones(tmp_path, monkeypatch):
    monkeypatch.setattr(_util, "_PRIVATE_DIRS", True)  # the POSIX branch, on any platform
    existing = tmp_path / "existing"
    existing.mkdir()
    before = stat.S_IMODE(existing.stat().st_mode)
    target = existing / "a" / "b" / "c"
    private_mkdir(target)
    private_mkdir(target)
    assert target.is_dir() and stat.S_IMODE(existing.stat().st_mode) == before
    if os.name != "nt":
        for created in (target, target.parent, target.parent.parent):
            assert stat.S_IMODE(created.stat().st_mode) == 0o700
    blocker = tmp_path / "file"
    blocker.write_text("x", encoding="utf-8")
    with pytest.raises(FileExistsError):
        private_mkdir(blocker / "below")


@pytest.mark.skipif(os.name == "nt", reason="permission bits are a POSIX matter")
def test_a_new_store_is_readable_by_its_owner_only(store, tmp_path, monkeypatch):
    home = tmp_path / "fresh-store"
    monkeypatch.setenv("TT_HOME", str(home))
    previous = os.umask(0o022)
    try:
        run = tt.init(project="p", argv=[])
        run.checkpoints.save({"step": 1}, step=1)
        run.finish()
        registry.promote(RunReader(run.dir), "m")
        imported = import_run(_bundle(tmp_path / "ok.ttrun.zip", _run_members()))
    finally:
        os.umask(previous)
    created = [home, home / "runs", run.dir, run.dir / "checkpoints", run.dir / "artifacts",
               home / "models", home / "models" / "m" / "v1", imported.paths.root,
               imported.paths.root / "metrics"]  # fmt: skip
    for directory in created:
        assert stat.S_IMODE(directory.stat().st_mode) == 0o700, directory.name


# --- checkpoints (PyTorch) -----------------------------------------------------------------------


class _RunsCodeWhenUnpickled:
    """Stands in for a hostile checkpoint: unpickling it creates a directory."""

    def __init__(self, marker: Path) -> None:
        self.marker = str(marker)

    def __reduce__(self):  # noqa: ANN204
        return (os.mkdir, (self.marker,))


def test_load_checkpoint_refuses_a_pickle_that_is_not_weights_only(tmp_path):
    torch = pytest.importorskip("torch")
    from training_tracker.torch import load_checkpoint

    assert inspect.signature(load_checkpoint).parameters["weights_only"].default is True
    marker = tmp_path / "code-ran"
    hostile = tmp_path / "hostile.pt"
    torch.save({"model": {"w": torch.zeros(2)}, "extra": _RunsCodeWhenUnpickled(marker)}, hostile)
    with pytest.raises(pickle.UnpicklingError, match="weights_only=False") as refused:
        load_checkpoint(hostile)
    assert "arbitrary code" in str(refused.value) and "you created" in str(refused.value)
    assert not marker.exists(), "nothing in the file was executed"

    # A plain pickle, which is what the SDK writes when torch is not loaded.
    plain = tmp_path / "step-000000001.pkl"
    with open(plain, "wb") as handle:
        pickle.dump({"step": 1, "extra": _RunsCodeWhenUnpickled(marker)}, handle)
    with pytest.raises(pickle.UnpicklingError, match="weights_only=False"):
        load_checkpoint(plain)
    assert not marker.exists()

    # Asking for it by name still works, and shows what the default prevented.
    load_checkpoint(hostile, weights_only=False)
    assert marker.is_dir()


def test_trainer_checkpoints_load_weights_only_and_resume_restores_best(store, monkeypatch):
    torch = pytest.importorskip("torch")
    from training_tracker.torch import load_checkpoint, select_device
    from training_tracker.trainer import Trainer

    def data(n, seed):  # noqa: ANN001, ANN202
        x = torch.randn(n, 8, generator=torch.Generator().manual_seed(seed))
        dataset = torch.utils.data.TensorDataset(x, x[:, :2].sum(dim=1, keepdim=True))
        return torch.utils.data.DataLoader(dataset, batch_size=32)

    def build(run):  # noqa: ANN001, ANN202
        torch.manual_seed(0)
        model = torch.nn.Linear(8, 1)
        optimizer = torch.optim.SGD(model.parameters(), lr=0.05, momentum=0.9)
        scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=1, gamma=0.5)
        return Trainer(
            run,
            model,
            optimizer,
            lambda m, batch, ctx: torch.nn.functional.mse_loss(m(batch[0]), batch[1]),
            backend=select_device(run, backend="cpu", probe=False),
            scheduler=scheduler,
        )

    run = tt.init(project="p", argv=[])
    result = build(run).fit(data(128, 0), data(64, 1), epochs=2)
    run.finish(status="failed")
    assert isinstance(result["best"], float)

    state = load_checkpoint(run.checkpoints.latest())  # weights_only is the default
    assert state["best"] == result["best"] and state["epoch"] == 2
    assert {"model", "optimizer", "scheduler", "step"} <= set(state)

    monkeypatch.setenv("TT_RESUME_FROM", run.id)
    time.sleep(0.05)
    resumed = tt.init(project="p", argv=[])
    trainer = build(resumed)
    assert trainer.best == result["best"] and (trainer.epoch, trainer.step) == (2, 8)
    assert trainer.scheduler.last_epoch == 2
    resumed.finish()


def test_analysis_runner_refuses_a_checkpoint_that_needs_full_pickle(store, tmp_path, monkeypatch):
    torch = pytest.importorskip("torch")
    from training_tracker.analysis import runner

    monkeypatch.setenv("TT_BACKEND", "cpu")
    marker = tmp_path / "code-ran"
    run = tt.init(project="p", argv=[])
    run.checkpoints.save(
        {"model": {}, "extra": _RunsCodeWhenUnpickled(marker)},
        step=1,
        saver=lambda state, path: torch.save(state, path),
        suffix=".pt",
    )
    run.finish()
    spec = tmp_path / "spec.py"
    spec.write_text("def build(request):\n    raise AssertionError('not reached')\n", "utf-8")
    with pytest.raises(SystemExit, match="weights_only=False"):
        runner.main(["--run-dir", str(run.dir), "--spec", str(spec)])
    assert not marker.exists()
    assert runner._trajectory(RunReader(run.dir)) == [], "and it is left out of a trajectory"
