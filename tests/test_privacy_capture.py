"""What a run records about the user and the machine, and credentials on the command line.

A credential given as an argument must reach the training script and nothing
else: these tests start runs with such arguments and then read every file of
the run directory, and of the queue, looking for the values. The rest checks
that whatever names this machine is recorded in the `local` block only.

No value here is a real credential. Each stands in for one, and is kept short
or assembled from pieces so that no secret scanner mistakes it for the real thing.
"""

from __future__ import annotations

import getpass
import hashlib
import json
import re
import shutil
import socket
import subprocess
import sys
import textwrap
import zipfile
from pathlib import Path, PurePosixPath, PureWindowsPath

import pytest

import training_tracker as tt
from training_tracker import _util
from training_tracker._util import atomic_write_json, new_run_id
from training_tracker.launcher import cli, supervisor
from training_tracker.launcher import queue as jobs
from training_tracker.launcher.cli import main as cli_main
from training_tracker.launcher.envspec import EnvSpec, venv_python
from training_tracker.launcher.supervisor import LaunchRequest, launch
from training_tracker.paths import queue_dir, runs_dir, trash_dir
from training_tracker.probes import provenance as prov
from training_tracker.report import write_log_entry, write_report
from training_tracker.sdk.config import REDACTED, redact, redact_argv, resolve_config
from training_tracker.settings import global_config_path
from training_tracker.store import RunReader
from training_tracker.store.layout import RunPaths

# Stand-ins for a credential given as `key=value`, as `--flag=value` and as the
# argument after a flag.
OVERRIDE = "abc123-override-value"
FLAG = "xyz-flag-value"
NEXT = "hunter2-next-argument"
VALUES = (OVERRIDE, FLAG, NEXT)
ARGUMENTS = [f"api_key={OVERRIDE}", f"--token={FLAG}", "--password", NEXT]
SHOWN = [f"api_key={REDACTED}", f"--token={REDACTED}", "--password", REDACTED]
# Values with the shape of a credential. Each is put together here, so that
# this file holds no string of the shape it tests for.
LOGIN_URL = "postgres://someone:" + "pw@db.example/x"
PROVIDER_TOKEN = "hf_" + "x" * 34
KEY_BLOCK = "-----BEGIN OPENSSH " + "PRIVATE KEY-----"

# The script proves that the real arguments reached it, without printing them.
INSTRUMENTED = """
    import hashlib, sys
    import training_tracker as tt
    run = tt.init(project="p", config={"lr": 0.1, "api_key": ""})
    print("received", hashlib.sha256("\\n".join(sys.argv[1:]).encode()).hexdigest())
    run.log({"loss": 1.0})
    run.finish()
"""
RECEIVED = "received " + hashlib.sha256("\n".join(["lr=0.5", *ARGUMENTS]).encode()).hexdigest()


def _script(tmp_path: Path, body: str, name: str = "train.py") -> list[str]:
    path = tmp_path / name
    path.write_text(textwrap.dedent(body), encoding="utf-8")
    return [sys.executable, str(path)]


def _launch(command: list[str], **kwargs) -> RunReader:
    kwargs.setdefault("echo", False)
    kwargs.setdefault("telemetry_interval", 0.3)
    return RunReader(launch(LaunchRequest(command=command, **kwargs)).run_dir)


def _files_holding(root: Path, values: tuple[str, ...] = VALUES) -> list[str]:
    """Names of the files under `root` that contain any of the values."""
    found = []
    for path in sorted(root.rglob("*")):
        if path.is_file():
            data = path.read_bytes()
            if any(value.encode("utf-8") in data for value in values):
                found.append(path.relative_to(root).as_posix())
    return found


def _is_absolute(value: str) -> bool:
    return (
        value.startswith("~")
        or PureWindowsPath(value).is_absolute()
        or PurePosixPath(value).is_absolute()
    )


# --- credentials on the command line ---------------------------------------------


def test_a_launched_run_stores_no_credential_from_its_command_line(store, tmp_path):
    command = [*_script(tmp_path, INSTRUMENTED), "lr=0.5", *ARGUMENTS]
    reader = _launch(command)
    assert reader.state() == "finished"
    assert RECEIVED in reader.log_tail("stdout"), "the script itself gets the real arguments"

    assert _files_holding(reader.paths.root) == []
    config = reader.config()
    assert config["api_key"] == REDACTED and config["lr"] == 0.5
    provenance = reader.provenance()
    assert provenance["command"]["argv"][1:] == ["lr=0.5", *SHOWN]
    assert provenance["config_sources"]["overrides"] == {"lr": 0.5, "api_key": REDACTED}
    assert reader.launch()["command"][2:] == ["lr=0.5", *SHOWN]

    # A relaunch is recorded as an event, which holds the command line too.
    _launch(command, resume_dir=reader.paths.root)
    (relaunch,) = [event for event in reader.events() if event["type"] == "relaunch"]
    assert relaunch["command"][2:] == ["lr=0.5", *SHOWN]
    assert _files_holding(reader.paths.root) == []


def test_a_run_that_never_calls_init_stores_no_credential_either(store, tmp_path):
    reader = _launch([*_script(tmp_path, "import sys"), *ARGUMENTS])
    assert reader.state() == "finished" and reader.meta()["instrumented"] is False
    assert _files_holding(reader.paths.root) == []
    assert reader.provenance()["command"]["argv"][2:] == SHOWN
    assert reader.launch()["command"][2:] == SHOWN


def test_a_command_that_cannot_start_records_no_credential_typed_as_the_program(store):
    # `NAME=value command` works in a shell, not after `tt run --`: nothing of that name exists.
    reader = _launch([f"api_key={OVERRIDE}", "python", "train.py"])
    assert reader.state() == "failed" and reader.meta()["instrumented"] is False
    assert _files_holding(reader.paths.root) == []
    failure = reader.status()["failure"]
    assert failure["type"] == "LaunchError"
    assert failure["message"].startswith(f"could not start api_key={REDACTED}: ")
    assert reader.meta()["name"].startswith(f"api_key={REDACTED}-")


def test_an_environment_with_no_interpreter_ends_as_a_failed_run(store, tmp_path):
    """A mistyped `-e venv:PATH` used to raise after the run directory was made."""
    missing = tmp_path / "private-project" / "venv-typo"
    reader = _launch(["python", "train.py"], env_spec=EnvSpec("venv", path=str(missing)))
    assert reader.state() == "failed"
    message = reader.status()["failure"]["message"]
    assert message == "could not start the command: the venv environment has no Python"
    (event,) = [event for event in reader.events() if event["type"] == "launch_failed"]
    assert event["error"] == message
    # The reason names the kind of environment, never the directory that was typed.
    assert "venv-typo" not in reader.paths.status_json.read_text(encoding="utf-8")


def test_a_command_that_cannot_start_records_the_reason_without_a_directory(store, monkeypatch):
    start = subprocess.Popen

    def popen(argv, *args, **kwargs):
        if argv[-1] == "train.py":
            # What POSIX says of a missing interpreter. Windows names no file.
            raise FileNotFoundError(2, "No such file or directory", "/opt/example/venv/bin/python")
        return start(argv, *args, **kwargs)

    monkeypatch.setattr(subprocess, "Popen", popen)
    reader = _launch(["python", "train.py"])
    assert reader.state() == "failed"
    message = reader.status()["failure"]["message"]
    assert re.fullmatch(r"could not start python[\w.]*: No such file or directory", message)
    (event,) = [event for event in reader.events() if event["type"] == "launch_failed"]
    assert event["error"] == message
    assert _files_holding(reader.paths.root, ("/opt/example",)) == []


PRINTS_ITS_ARGUMENTS = """
    import sys
    print("starting with", sys.argv[1:])
    print("still running", flush=True)
    sys.stderr.write("Namespace(first=%r, last=%r)\\n" % (sys.argv[1], sys.argv[-1]))
    sys.exit(3)
"""


def test_a_credential_the_script_prints_is_kept_out_of_the_captured_output(store, tmp_path):
    reader = _launch([*_script(tmp_path, PRINTS_ITS_ARGUMENTS), *ARGUMENTS])
    assert reader.state() == "failed"
    assert _files_holding(reader.paths.root) == []
    printed = reader.log_tail("stdout").splitlines()
    assert printed == [f"starting with {SHOWN!r}", "still running"], "the rest of the log is kept"
    expected = f"Namespace(first={SHOWN[0]!r}, last={SHOWN[-1]!r})"
    assert reader.log_tail("stderr").strip() == expected
    assert reader.status()["failure"]["stderr"] == expected


def test_only_values_long_enough_to_be_unmistakable_are_replaced_in_output():
    # Replacing a short value everywhere would wreck the log: `1`, `abc`.
    command = ["train.py", "--password", "abc", f'api_key="{OVERRIDE}"', "token=1", "lr=0.125"]
    assert redact_argv(command)[2:5] == [REDACTED, f"api_key={REDACTED}", f"token={REDACTED}"]
    assert supervisor._hidden_in_output(command) == [f'"{OVERRIDE}"'.encode(), OVERRIDE.encode()]
    assert supervisor._hidden_in_output(["train.py", "lr=0.125", "--epochs", "30"]) == []


def test_a_script_run_without_the_launcher_stores_no_credential(store, monkeypatch):
    monkeypatch.setattr(sys, "argv", ["train.py", *ARGUMENTS])
    run = tt.init(project="p", config={"api_key": "", "lr": 0.1})
    assert run.config.api_key == OVERRIDE, "in memory the script keeps the real value"
    run.finish()
    assert _files_holding(run.dir) == []
    reader = RunReader(run.dir)
    assert reader.config()["api_key"] == REDACTED
    assert reader.provenance()["command"]["argv"] == ["train.py", *SHOWN]


def test_resume_is_refused_when_the_command_held_a_credential(store, tmp_path, monkeypatch):
    reader = _launch([*_script(tmp_path, "import sys"), *ARGUMENTS])
    monkeypatch.setattr(cli, "launch", lambda request: pytest.fail("nothing may be started"))
    with pytest.raises(SystemExit) as refused:
        cli_main(["resume", reader.id])
    message = str(refused.value)
    assert "credential" in message and "environment variable" in message and "tt run" in message
    assert not any(value in message for value in VALUES)


def test_resume_still_works_for_a_command_without_credentials(store, tmp_path):
    reader = _launch([*_script(tmp_path, INSTRUMENTED), "lr=0.5"])
    assert cli_main(["resume", reader.id, "--quiet"]) == 0
    assert "relaunch" in [event["type"] for event in reader.events()]


def test_resume_refuses_an_imported_run(store, monkeypatch):
    run = tt.init(project="p", argv=[])
    run.finish()
    # Whatever an imported run still holds, nothing in it may be executed.
    atomic_write_json(
        run.paths.launch_json, {"imported": True, "command": ["python", "anything.py"]}
    )
    monkeypatch.setattr(cli, "launch", lambda request: pytest.fail("nothing may be started"))
    with pytest.raises(SystemExit, match="imported from a bundle"):
        cli_main(["resume", run.id])


@pytest.mark.parametrize(
    ("argv", "expected"),
    [
        (["api_key=abc123"], [f"api_key={REDACTED}"]),
        (["--token=xyz"], [f"--token={REDACTED}"]),
        (["--password", "hunter2"], ["--password", REDACTED]),
        (["-password=hunter2"], [f"-password={REDACTED}"]),
        (["wandb.api-key=abc"], [f"wandb.api-key={REDACTED}"]),
        (["secrets.anything=abc"], [f"secrets.anything={REDACTED}"]),
        (["--hfToken", "abc", "next"], ["--hfToken", REDACTED, "next"]),
        # The argument after a flag is its value only if it is not a flag itself.
        (["--token", "--verbose", "x"], ["--token", "--verbose", "x"]),
        (["--token=", "x"], ["--token=", "x"]),
        # A name that ends in `key` is a credential when its value is long enough to be one.
        (["--wandb-key", "k" * 16], ["--wandb-key", REDACTED]),
        (["--wandb_key=" + "k" * 16], [f"--wandb_key={REDACTED}"]),
        (["wandb_key=" + "k" * 16], [f"wandb_key={REDACTED}"]),
        (["--sort-key", "name", "sort_key=name"], ["--sort-key", "name", "sort_key=name"]),
        # `api_key` is a credential however short its value, and whatever comes before it.
        (["wandb_api_key=abc"], [f"wandb_api_key={REDACTED}"]),
        (["--wandb-api-key", "abc"], ["--wandb-api-key", REDACTED]),
        # A count of tokens is a setting, not a credential.
        (["--max-tokens", "512"], ["--max-tokens", "512"]),
        (["--max-tokens=512"], ["--max-tokens=512"]),
        (["--max_new_tokens", "64"], ["--max_new_tokens", "64"]),
        # A value can be a credential whatever it is called.
        (["--db", LOGIN_URL], ["--db", REDACTED]),
        ([f"db={LOGIN_URL}"], [f"db={REDACTED}"]),
        # Ordinary arguments are recorded as given.
        (
            ["train.py", "lr=3e-4", "max_tokens=512", "--epochs", "3", "name=a=b", "--flag"],
            ["train.py", "lr=3e-4", "max_tokens=512", "--epochs", "3", "name=a=b", "--flag"],
        ),
    ],
)
def test_redact_argv(argv, expected):
    assert redact_argv(argv) == expected


def test_redact_argv_leaves_the_real_command_untouched():
    command = ["python", "train.py", *ARGUMENTS]
    assert redact_argv(command) == ["python", "train.py", *SHOWN]
    assert command == ["python", "train.py", *ARGUMENTS], "the caller still has to run it"


# --- the queue -------------------------------------------------------------------


def _queue_files_holding() -> list[str]:
    return _files_holding(queue_dir())


def test_a_finished_queue_job_no_longer_holds_the_credential(store, tmp_path, capsys):
    command = [*_script(tmp_path, INSTRUMENTED), "lr=0.5", *ARGUMENTS]
    job = jobs.add(LaunchRequest(command=command, echo=False, telemetry_interval=0.3))
    # A waiting job has to keep the real command: the worker runs it from this file.
    assert jobs.get(job["id"])["request"]["command"] == command

    # What is shown never includes the values, even now.
    for arguments in (["queue", "ls"], ["queue", "ls", "--all"], ["queue", "ls", "--json"]):
        assert cli_main(arguments) == 0
        shown = capsys.readouterr().out
        assert job["id"] in shown and not any(value in shown for value in VALUES)
    assert cli_main(["queue", "ls", "--json"]) == 0
    (listed,) = json.loads(capsys.readouterr().out)
    assert listed["request"]["command"][2:] == ["lr=0.5", *SHOWN]

    (ran,) = jobs.run_worker(echo=False)
    assert ran["state"] == "done"
    reader = RunReader(runs_dir() / ran["run_id"])
    assert RECEIVED in reader.log_tail("stdout"), "the job ran with the real arguments"

    assert _queue_files_holding() == []
    assert jobs.get(job["id"])["request"]["command"][2:] == ["lr=0.5", *SHOWN]
    assert ran["request"]["command"][2:] == ["lr=0.5", *SHOWN]
    assert _files_holding(reader.paths.root) == []
    assert cli_main(["queue", "ls", "--all"]) == 0
    assert not any(value in capsys.readouterr().out for value in VALUES)


def test_a_job_file_drops_the_credential_as_soon_as_the_job_stops_waiting(store):
    command = ["python", "train.py", *ARGUMENTS]
    for outcome in ("cancelled", "running", "failed", "stopped", "done"):
        job = jobs.add(
            LaunchRequest(command=list(command)),
            sweep={"id": "s", "params": {"api_key": OVERRIDE, "lr": "0.1"}},
        )
        assert _queue_files_holding() == [f"{job['id']}.json"]
        if outcome == "cancelled":
            jobs.cancel(job["id"])
        else:
            job["state"] = outcome
            jobs._save(job)
        assert _queue_files_holding() == [], outcome
        stored = jobs.get(job["id"])
        assert stored["request"]["command"] == ["python", "train.py", *SHOWN]
        assert stored["sweep"]["params"] == {"api_key": REDACTED, "lr": "0.1"}


def test_a_job_left_running_by_a_dead_worker_holds_no_credential(store):
    job = jobs.add(LaunchRequest(command=["python", "train.py", *ARGUMENTS]))
    # As an older version would have left it: marked running, command in clear.
    job["state"] = "running"
    atomic_write_json(queue_dir() / f"{job['id']}.json", job)
    assert _queue_files_holding() == [f"{job['id']}.json"]
    assert jobs.run_worker(echo=False) == []
    assert jobs.get(job["id"])["state"] == "failed"
    assert _queue_files_holding() == []


# --- which names are credentials ---------------------------------------------------

CREDENTIAL_NAMES = [
    "token",
    "hf_token",
    "HF_TOKEN",
    "hfToken",
    "accessToken",
    "access_token",
    "authtoken",
    "api_tokens",
    "token_value",
    "hf_token_file",
    "id_token",
    "refresh_token",
    "hub_token",
    "session_token",
    "secret",
    "client_secret",
    "clientSecret",
    "password",
    "dbPassword",
    "passwd",
    "pwd",
    "passphrase",
    "credential",
    "credentials",
    "api_key",
    "api-key",
    "apikey",
    "apiKey",
    "access_key",
    "aws_secret_access_key",
    "private_key",
    "auth",
    "authorization",
    "bearer",
    "cookie",
    "session",
    "session_id",
    "jwt",
    "dsn",
    "sentry_dsn",
    "connection_string",
    "pat",
    "github_pat",
    "signature",
]

ORDINARY_NAMES = [
    "monkey",
    "tokenizer",
    "max_tokens",
    "num_tokens",
    "max_new_tokens",
    "tokens_per_batch",
    "keep_last",
    "session_length",
    "author",
    "pattern",
    "patience",
    "path",
    "design",
    "hotkey",
    "sort_keys",
    "unknown_keys",
    "lr",
]

MODEL_TOKEN_SETTINGS = [
    ("pad_token_id", 1),
    ("mask_token_id", 4),
    ("eos_token_id", 2),
    ("token_dropout", True),
    ("average_tokens_across_devices", True),
    ("token_type_ids", 2),
    ("tokens_to_add", 1),
    ("pad_token", "<pad>"),
    ("mask_token", "<mask>"),
    ("additional_special_tokens", ["<extra>"]),
]


@pytest.mark.parametrize("name", CREDENTIAL_NAMES)
def test_values_under_credential_names_are_redacted(name):
    assert redact({name: "v"}) == {name: REDACTED}
    assert redact({"nested": {name: 5}}) == {"nested": {name: REDACTED}}
    assert redact_argv([f"{name}=v", f"--{name}", "v"]) == [
        f"{name}={REDACTED}",
        f"--{name}",
        REDACTED,
    ]


@pytest.mark.parametrize("name", ORDINARY_NAMES)
def test_values_under_ordinary_names_are_kept(name):
    long_value = "an-ordinary-value-of-some-length"
    for value in ("v", 512, True, long_value):
        assert redact({name: value}) == {name: value}
    assert redact_argv([f"{name}={long_value}", f"--{name}", long_value]) == [
        f"{name}={long_value}",
        f"--{name}",
        long_value,
    ]


@pytest.mark.parametrize(("name", "value"), MODEL_TOKEN_SETTINGS)
def test_model_and_tokenizer_token_settings_are_kept(name, value):
    assert redact({name: value}) == {name: value}


def test_model_token_settings_beside_hub_token():
    hub_value = "abc" + "defghijklmnop"
    assert redact({"model": {"pad_token_id": 1, "hub_token": hub_value}}) == {
        "model": {"pad_token_id": 1, "hub_token": REDACTED}
    }
    assert redact_argv(
        ["--pad_token_id", "0", "pad_token_id=0", "--hub_token", "abc", "hub_token=abc"]
    ) == [
        "--pad_token_id",
        "0",
        "pad_token_id=0",
        "--hub_token",
        REDACTED,
        f"hub_token={REDACTED}",
    ]


@pytest.mark.parametrize("name", ["key", "wandb_key", "openai_key", "ssh-key", "signingKey"])
def test_a_name_ending_in_key_is_a_credential_when_its_value_is_long(name):
    long_value = "k" * 16
    assert redact({name: long_value}) == {name: REDACTED}
    assert redact({name: [long_value, "short"]}) == {name: [REDACTED, "short"]}
    for kept in ("k" * 15, "name", 1234567890123456789, True):
        assert redact({name: kept}) == {name: kept}


def test_unset_credentials_are_left_as_they_are():
    unset = {"api_key": "", "hf_token": None, "auth": False}
    assert redact(unset) == unset


class _Array:
    """Stands in for a NumPy array: comparing it with a constant has no single truth value."""

    __hash__ = None

    def __eq__(self, other):
        raise ValueError("the truth value of an array is ambiguous")


def test_a_config_value_that_cannot_be_compared_does_not_stop_the_run(store):
    array = _Array()
    cleaned = redact({"mean": array, "items": [array], "hf_token": array})
    assert cleaned["mean"] is array and cleaned["items"][0] is array
    assert cleaned["hf_token"] == REDACTED
    run = tt.init(project="p", config={"mean": array, "lr": 0.1}, argv=[])
    run.finish()
    assert RunReader(run.dir).config()["lr"] == 0.1


def test_every_value_inside_a_credential_table_is_redacted(tmp_path):
    config_file = tmp_path / "c.toml"
    config_file.write_text(
        "lr = 0.5\n"
        "[secrets]\n"
        'hf = "abc"\n'
        "retries = 3\n"
        "[secrets.inner]\n"
        'other = "def"\n'
        'several = ["ghi", "jkl"]\n'
        "[auth]\n"
        'user = "someone"\n'
        "enabled = true\n"
        "disabled = false\n"
        "[credentials.service]\n"
        'value = "mno"\n'
        "[optim]\n"
        'name = "adam"\n',
        encoding="utf-8",
    )
    resolved, _ = resolve_config(None, ["--config", str(config_file)])
    assert redact(resolved) == {
        "lr": 0.5,
        "secrets": {
            "hf": REDACTED,
            "retries": REDACTED,
            "inner": {"other": REDACTED, "several": [REDACTED, REDACTED]},
        },
        "auth": {"user": REDACTED, "enabled": REDACTED, "disabled": False},
        "credentials": {"service": {"value": REDACTED}},
        "optim": {"name": "adam"},
    }
    # The record of an override agrees with the config it changed.
    _, sources = resolve_config({"secrets": {"hf": ""}}, ["secrets.hf=abc", "optim.name=sgd"])
    assert redact(sources)["overrides"] == {"secrets.hf": REDACTED, "optim.name": "sgd"}


def test_a_table_named_key_hides_its_long_values_only():
    long_value = "k" * 20
    config = {"key": {"service": long_value, "kind": "short"}, "keys": {"service": long_value}}
    assert redact(config) == {
        "key": {"service": REDACTED, "kind": "short"},
        "keys": {"service": long_value},
    }


def test_values_shaped_like_credentials_are_redacted_under_any_name():
    for value in (PROVIDER_TOKEN, KEY_BLOCK, LOGIN_URL):
        assert redact({"note": value, "items": [value]}) == {"note": REDACTED, "items": [REDACTED]}
        assert redact_argv(["--note", value, value]) == ["--note", REDACTED, REDACTED]
    ordinary = (
        "https://example.org:8080/data",
        "hf_hub",
        "sk-learn-random-forest-v2",
        "a@b.example",
    )
    for value in ordinary:
        assert redact({"note": value}) == {"note": value}
        assert redact_argv(["--note", value, f"note={value}"]) == ["--note", value, f"note={value}"]


# --- environment variables ---------------------------------------------------------


def test_env_vars_hold_no_local_paths(store, tmp_path, monkeypatch):
    run_dir = runs_dir() / new_run_id()
    monkeypatch.setenv("TT_RUN_DIR", str(run_dir))
    monkeypatch.setenv("VIRTUAL_ENV", "D:/venvs/example")
    monkeypatch.setenv("PYTORCH_KERNEL_CACHE_PATH", str(tmp_path / "kernels"))
    monkeypatch.setenv("PYTORCH_EXAMPLE_OPTIONS", "segments:True;cache=/opt/example/cache")
    monkeypatch.setenv("PYTORCH_ENABLE_MPS_FALLBACK", "1")
    monkeypatch.setenv("PYTORCH_CUDA_ALLOC_CONF", "max_split_size_mb:128")
    monkeypatch.setenv("TT_BACKEND", "cpu")
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "0,1")
    run = tt.init(project="p", argv=[])
    run.finish()
    assert run.dir == run_dir

    provenance = RunReader(run.dir).provenance()
    recorded = provenance["env_vars"]
    assert recorded["PYTORCH_ENABLE_MPS_FALLBACK"] == "1" and recorded["TT_BACKEND"] == "cpu"
    assert recorded["PYTORCH_CUDA_ALLOC_CONF"] == "max_split_size_mb:128"
    assert recorded["CUDA_VISIBLE_DEVICES"] == "0,1"
    moved = {"VIRTUAL_ENV", "TT_HOME", "TT_RUN_DIR", "PYTORCH_KERNEL_CACHE_PATH",
             "PYTORCH_EXAMPLE_OPTIONS"}  # fmt: skip
    assert not moved & set(recorded)
    assert not [key for key, value in recorded.items() if _is_absolute(value)]

    # They are still recorded, where every reader knows to leave them out.
    local = provenance["local"]["env"]
    assert moved <= set(local)
    assert local["VIRTUAL_ENV"] == "D:/venvs/example" and local["TT_HOME"] == str(store)
    assert local["TT_RUN_DIR"] == str(run_dir)


def test_a_launched_run_records_its_run_directory_in_the_local_block_only(store, tmp_path):
    reader = _launch([*_script(tmp_path, INSTRUMENTED), "lr=0.5"])
    provenance = reader.provenance()
    assert provenance["env_vars"].get("TT_SUPERVISED") == "1"
    assert not {"TT_HOME", "TT_RUN_DIR", "VIRTUAL_ENV"} & set(provenance["env_vars"])
    assert not [key for key, value in provenance["env_vars"].items() if _is_absolute(value)]
    assert provenance["local"]["env"]["TT_RUN_DIR"] == str(reader.paths.root)
    shared = {key: value for key, value in provenance.items() if key != "local"}
    assert str(store) not in json.dumps(shared).replace("\\\\", "\\")


# --- how the run was launched ------------------------------------------------------

_SEPARATOR = re.compile(r"[\\/]")


@pytest.mark.parametrize(
    ("spec", "expected"),
    [
        ({"kind": "current"}, {"kind": "current"}),
        ({"kind": "pixi", "name": "rocm"}, {"kind": "pixi", "name": "rocm"}),
        (
            {"kind": "pixi", "name": "rocm", "manifest": "D:/work/example/pixi.toml"},
            {"kind": "pixi", "name": "rocm"},
        ),
        ({"kind": "venv", "path": "D:/venvs/example"}, {"kind": "venv"}),
        ({"kind": "python", "path": "/opt/example/bin/python"}, {"kind": "python"}),
        # A name is cut down too, in case one was given as a path.
        ({"kind": "pixi", "name": "D:\\venvs\\example"}, {"kind": "pixi", "name": "example"}),
        (None, {}),
    ],
)
def test_launched_as_keeps_the_kind_and_a_bare_name(spec, expected):
    assert prov.launched_as(spec) == expected


@pytest.mark.parametrize(
    "spec",
    [
        {"kind": "venv", "path": "D:/venvs/example"},
        {"kind": "python", "path": "D:\\venvs\\example\\python.exe"},
        {"kind": "pixi", "name": "rocm", "manifest": "/opt/example/pixi.toml"},
    ],
)
def test_an_instrumented_run_records_environment_paths_in_the_local_block_only(
    store, monkeypatch, spec
):
    # What `tt run` prepares before it starts the script.
    paths = RunPaths(runs_dir() / new_run_id())
    atomic_write_json(paths.launch_json, {"created": 1.0, "environment": spec})
    monkeypatch.setenv("TT_RUN_DIR", str(paths.root))
    run = tt.init(project="p", argv=[])
    run.finish()

    provenance = RunReader(run.dir).provenance()
    launched = provenance["environment"]["launched_as"]
    assert launched == prov.launched_as(spec) and set(launched) <= {"kind", "name"}
    assert not any(_SEPARATOR.search(str(value)) for value in launched.values())
    assert not _SEPARATOR.search(provenance["environment"]["name"])
    assert provenance["local"]["launched_as"] == spec, "the paths are kept, as local details"
    shared = json.dumps({key: value for key, value in provenance.items() if key != "local"})
    assert "venvs" not in shared and "/opt/example" not in shared


@pytest.mark.parametrize("kind", ["venv", "python"])
def test_a_run_that_never_calls_init_records_a_bare_environment_name(store, tmp_path, kind):
    # An interpreter that cannot start: the run fails before any script could call init().
    interpreter = venv_python(str(tmp_path / "venvs" / "example"))
    interpreter.parent.mkdir(parents=True)
    interpreter.write_bytes(b"")
    path = tmp_path / "venvs" / "example" if kind == "venv" else interpreter
    reader = _launch(["python", "train.py"], env_spec=EnvSpec(kind, path=str(path)))
    assert reader.state() == "failed" and reader.meta()["instrumented"] is False

    environment = reader.provenance()["environment"]
    assert environment["name"] == path.name and environment["inspected"] is False
    assert not _SEPARATOR.search(environment["name"])
    assert environment["launched_as"] == {"kind": kind}
    assert str(tmp_path) not in json.dumps(environment).replace("\\\\", "\\")
    assert reader.provenance()["local"]["launched_as"] == {"kind": kind, "path": str(path)}
    # The name is what listings, comparisons and reports print.
    assert cli.summarize(reader)["environment"] == path.name
    html_path, md_path = write_report([reader], tmp_path / "out" / "report.html")
    log_entry = write_log_entry(reader, None, tmp_path / "out")
    for written in (html_path, md_path, log_entry):
        text = written.read_text(encoding="utf-8")
        assert path.name in text and "venvs" not in text, written.name


# --- the store on a shared machine -------------------------------------------------


@pytest.fixture
def created_with(monkeypatch):
    """The mode each new directory is created with, by path.

    Taken from the call, because Windows has no permission bits to read back
    afterwards. `private_mkdir` is made to behave as it does on POSIX.
    """
    monkeypatch.setattr(_util, "_PRIVATE_DIRS", True)
    modes: dict[Path, int] = {}
    mkdir = Path.mkdir

    def recording(self, mode=0o777, parents=False, exist_ok=False):
        if not self.exists():
            modes[Path(self)] = mode
        mkdir(self, mode, parents, exist_ok)

    monkeypatch.setattr(Path, "mkdir", recording)
    return modes


def test_the_queue_directory_is_made_for_its_owner_only(store, created_with):
    # Job files hold command lines. Each of these can be the first to need the directory.
    def add() -> None:
        jobs.add(LaunchRequest(command=["python", "train.py"]))

    def work() -> None:
        assert jobs.run_worker(echo=False, max_jobs=0) == []

    for first_use in (add, jobs.request_stop, work):
        shutil.rmtree(queue_dir(), ignore_errors=True)
        created_with.clear()
        first_use()
        assert created_with[queue_dir()] == 0o700, first_use.__name__


def test_directories_made_inside_the_store_later_are_private_too(store, tmp_path, created_with):
    picture = tmp_path / "curve.png"
    picture.write_bytes(b"not really a picture")
    run = tt.init(project="p", argv=[])
    assert run.log_artifact(picture, name="plots/curve.png") is not None
    run.finish()
    assert created_with[run.paths.artifacts_dir / "plots"] == 0o700

    # An imported run has no `control` directory until someone asks it to stop.
    shutil.rmtree(run.paths.control_dir)
    created_with.clear()
    assert cli_main(["stop", run.id]) == 0
    assert created_with[run.paths.control_dir] == 0o700
    # The fake run's writer has exited before removal.
    status = json.loads(run.paths.status_json.read_text(encoding="utf-8"))
    status.update(pid=None, supervisor_pid=None)
    run.paths.status_json.write_text(json.dumps(status), encoding="utf-8")
    assert cli_main(["rm", run.id]) == 0
    assert created_with[trash_dir()] == 0o700


# --- the command line --------------------------------------------------------------

USER = "sentinel-user-name"
HOST = "sentinel-host-name"


@pytest.fixture
def recorded_run(store, monkeypatch):
    """A finished run recorded under a user and host name that occur nowhere else."""
    monkeypatch.setattr(getpass, "getuser", lambda: USER)
    monkeypatch.setattr(socket, "gethostname", lambda: HOST)
    config = {"lr": 0.1, "data_dir": str(store.parent / "datasets")}
    run = tt.init(project="p", config=config, argv=[])
    run.log({"loss": 0.5})
    run.finish()
    return RunReader(run.dir)


def test_show_json_leaves_out_the_local_block_unless_asked(
    recorded_run, store, monkeypatch, capsys
):
    monkeypatch.setattr(Path, "home", classmethod(lambda cls: store.parent))
    local = recorded_run.provenance()["local"]
    assert local["user"] == USER and local["host"] == HOST

    assert cli_main(["show", recorded_run.id, "--json"]) == 0
    printed = capsys.readouterr().out
    shown = json.loads(printed)
    assert "local" not in shown["provenance"]
    assert USER not in printed and HOST not in printed
    assert shown["provenance"]["environment"]["python"]
    # The home directory is not spelled out either, wherever the run recorded it.
    assert shown["config"] == {"lr": 0.1, "data_dir": str(Path("~") / "datasets")}
    assert str(store.parent) not in printed.replace("\\\\", "\\")

    assert cli_main(["show", recorded_run.id, "--json", "--local"]) == 0
    with_local = json.loads(capsys.readouterr().out)
    assert with_local["provenance"]["local"] == local
    assert with_local["config"]["data_dir"] == str(store.parent / "datasets")
    assert recorded_run.provenance()["local"] == local, "the record itself is not changed"


def test_show_and_ls_write_the_home_directory_as_a_tilde(recorded_run, store, monkeypatch, capsys):
    monkeypatch.setattr(Path, "home", classmethod(lambda cls: store.parent))
    assert cli_main(["show", recorded_run.id]) == 0
    printed = capsys.readouterr().out
    expected = Path("~") / "home" / "runs" / recorded_run.id
    assert f"directory    {expected}" in printed
    assert str(store.parent) not in printed

    monkeypatch.setenv("TT_HOME", str(store.parent / "empty"))
    assert cli_main(["ls"]) == 0
    assert capsys.readouterr().out.strip() == f"no runs in {Path('~') / 'empty'}"


def test_doctor_writes_the_home_directory_as_a_tilde(store, monkeypatch, capsys):
    monkeypatch.setattr(Path, "home", classmethod(lambda cls: store.parent))
    store.mkdir(parents=True, exist_ok=True)
    venv = (store.parent / "venvs" / "example").as_posix()
    global_config_path().write_text(
        f'[backends.environments]\nrocm = {{ venv = "{venv}" }}\n', encoding="utf-8"
    )
    assert cli_main(["doctor"]) == 0
    printed = capsys.readouterr().out
    assert f"store        {Path('~') / 'home'}" in printed
    assert "config       tt config path" in printed
    assert f"rocm       venv:{Path('~') / 'venvs' / 'example'}" in printed
    assert str(store.parent) not in printed


def test_tilde_replaces_whole_directories_only(tmp_path, monkeypatch):
    home = tmp_path / "sam"
    monkeypatch.setattr(Path, "home", classmethod(lambda cls: home))
    assert cli._tilde(home / "store") == str(Path("~") / "store")
    assert cli._tilde(home) == "~"
    assert (
        cli._tilde(f"venv:{home / 'venvs' / 'example'}")
        == f"venv:{Path('~') / 'venvs' / 'example'}"
    )
    assert cli._tilde(f'File "{home.as_posix()}/train.py", line 3') == 'File "~/train.py", line 3'
    sibling = tmp_path / "samantha" / "store"
    assert cli._tilde(sibling) == str(sibling)
    below_another = f"data{home.as_posix()}/store"
    assert cli._tilde(below_another) == below_another
    assert cli._tilde("pixi:rocm") == "pixi:rocm"


def test_export_include_logs_adds_the_logs(recorded_run, tmp_path, capsys):
    recorded_run.paths.stdout.write_bytes(b"epoch 1 done\n")

    def members(*flags: str) -> dict[str, bytes]:
        target = tmp_path / f"bundle{len(flags)}.zip"
        assert cli_main(["export", recorded_run.id, "-o", str(target), *flags]) == 0
        assert capsys.readouterr().out.strip() == str(target)
        with zipfile.ZipFile(target) as archive:
            return {name: archive.read(name) for name in archive.namelist()}

    assert "run/stdout.log" not in members()
    assert members("--include-logs")["run/stdout.log"] == b"epoch 1 done\n"


def test_export_warns_when_asked_for_what_a_shared_bundle_should_not_hold(
    recorded_run, tmp_path, capsys
):
    patch = recorded_run.paths.artifacts_dir / "dirty.patch"
    patch.write_bytes(b"+uncommitted line\n")

    def warnings(*flags: str) -> str:
        target = tmp_path / f"bundle{len(flags)}.zip"
        assert cli_main(["export", recorded_run.id, "-o", str(target), *flags]) == 0
        captured = capsys.readouterr()
        assert captured.out.strip() == str(target), "standard output is the path alone"
        return captured.err

    assert warnings() == ""
    assert "dirty.patch" in warnings("--include-patch")
    assert "user" in warnings("--keep-local", "--checkpoints")
    patch.unlink()
    assert warnings("--include-patch", "--include-logs", "--checkpoints") == ""


def test_export_help_says_what_a_default_bundle_leaves_out(capsys):
    with pytest.raises(SystemExit):
        cli_main(["export", "--help"])
    text = " ".join(capsys.readouterr().out.split())
    for phrase in ("stdout.log", "uncommitted diff", "--include-logs", "--include-packages",
                   "Binary files are not searched", "Installed packages become a count",
                   "before you publish"):  # fmt: skip
        assert phrase in text


def test_serve_without_its_dependencies_does_not_name_a_package_index(monkeypatch):
    monkeypatch.setitem(sys.modules, "training_tracker.server.app", None)
    with pytest.raises(SystemExit) as refused:
        cli_main(["serve", "--no-browser"])
    message = str(refused.value)
    assert 'pip install -e ".[server]"' in message and "pixi run serve" in message
    # Installing by name would fetch whatever a public index holds under that name.
    assert not re.search(r"pip install\s+['\"]?training", message)


def test_a_count_of_tokens_is_recorded_and_a_token_is_not():
    """`batch_tokens=3072` is a hyperparameter; hidden, a run's record lost its batch size."""
    from training_tracker.sdk.config import redact, redact_argv

    counts = {"batch_tokens": 3072, "prompt_tokens": 12.5, "optim": {"warm_tokens": 100}}
    assert redact(counts) == counts
    assert redact({"batch_tokens": "3072"}) == {"batch_tokens": "3072"}
    assert redact_argv(["train.py", "batch_tokens=3072", "--batch-tokens", "3072"]) == [
        "train.py",
        "batch_tokens=3072",
        "--batch-tokens",
        "3072",
    ]
    # Text under the same names is still a credential, and so is a number under `token`.
    assert redact({"tokens": "abc"}) == {"tokens": "<redacted>"}
    assert redact({"tokens": ["abc", "def"]}) == {"tokens": ["<redacted>", "<redacted>"]}
    assert redact({"api_tokens": 5}) == {"api_tokens": "<redacted>"}
    assert redact({"hf_token": 12345}) == {"hf_token": "<redacted>"}
    assert redact_argv(["tokens=abc"]) == ["tokens=<redacted>"]
