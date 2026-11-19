"""Unexpected CLI crash logs, backend error messages, and plain-text output."""

from __future__ import annotations

import json
import os
import platform
import re
import sys

import pytest

import training_tracker as tt
from training_tracker import backends
from training_tracker.backends.base import Backend
from training_tracker.launcher import cli


class _Fake(Backend):
    def __init__(self, name: str, available: bool) -> None:
        self.name = name
        self._available = available

    def available(self) -> bool:
        return self._available


@pytest.fixture
def fake_backends(monkeypatch):
    registry = {
        "rocm": _Fake("rocm", False),
        "directml": _Fake("directml", True),
        "cpu": _Fake("cpu", True),
    }
    monkeypatch.setattr(backends, "_REGISTRY", registry)
    return registry


def test_unexpected_error_writes_crash_log_and_three_lines_on_stderr(store, monkeypatch, capsys):
    def explode(_request):
        raise RuntimeError("boom\nsecond line")

    monkeypatch.setattr(cli, "launch", explode)
    code = cli.main(["run", "--", sys.executable, "train.py", "api_key=supersecret123"])
    assert code == 1

    captured = capsys.readouterr()
    assert captured.out == ""
    # The launcher's own "[tt] launching ..." line comes first; the crash report is the last three.
    lines = captured.err.splitlines()[-3:]
    assert len(lines) == 3
    assert "RuntimeError: boom second line" in lines[0]
    crashes_dir = store / "crashes"
    assert crashes_dir.is_dir()
    if os.name != "nt":
        assert (crashes_dir.stat().st_mode & 0o777) == 0o700
    (log_path,) = list(crashes_dir.iterdir())
    assert re.fullmatch(r"crash-\d{8}-\d{6}\.log", log_path.name)
    assert str(log_path) in lines[1]
    assert "private" in lines[2] and "https://github.com/waramos/reapoch/issues" in lines[2]

    content = log_path.read_text(encoding="utf-8")
    assert tt.__version__ in content
    assert platform.python_version() in content
    assert platform.platform() in content
    assert "api_key=<redacted>" in content and "supersecret123" not in content
    assert "Traceback (most recent call last):" in content
    assert "RuntimeError: boom" in content


def test_unexpected_error_with_json_on_covered_command_returns_internal(store, monkeypatch, capsys):
    monkeypatch.setattr(cli, "list_runs", lambda **_kw: (_ for _ in ()).throw(RuntimeError("bad")))
    assert cli.main(["ls", "--json"]) == 1
    captured = capsys.readouterr()
    assert json.loads(captured.out) == {
        "error": {"kind": "internal", "message": "RuntimeError: bad"}
    }
    assert len(captured.err.splitlines()) == 3
    assert len(list((store / "crashes").iterdir())) == 1


def test_non_covered_lookup_error_also_writes_crash_log(store, monkeypatch, capsys):
    monkeypatch.setattr(cli, "cmd_reindex", lambda _args: (_ for _ in ()).throw(KeyError("gone")))
    assert cli.main(["reindex"]) == 1
    assert len(capsys.readouterr().err.splitlines()) == 3
    assert len(list((store / "crashes").iterdir())) == 1


def test_tt_traceback_env_prints_traceback_instead_of_catching(store, monkeypatch):
    monkeypatch.setenv("TT_TRACEBACK", "1")
    monkeypatch.setattr(cli, "list_runs", lambda **_kw: (_ for _ in ()).throw(RuntimeError("dev")))
    with pytest.raises(RuntimeError, match="dev"):
        cli.main(["ls"])
    assert not (store / "crashes").exists()


def test_expected_errors_and_interrupt_keep_their_behaviour(store, monkeypatch):
    with pytest.raises(SystemExit) as stopped:
        cli.main(["--version"])
    assert stopped.value.code == 0

    with pytest.raises(SystemExit) as bad_usage:
        cli.main(["ls", "--no-color"])
    assert bad_usage.value.code == 2

    monkeypatch.setattr(cli, "list_runs", lambda **_kw: (_ for _ in ()).throw(KeyboardInterrupt()))
    assert cli.main(["ls"]) == 130
    assert not (store / "crashes").exists()


def test_unknown_backend_ends_with_one_line_listing_available_backends(
    store, fake_backends, capsys
):
    run = tt.init(project="p", argv=[])
    run.finish()
    run.paths.launch_json.write_text(
        json.dumps({"command": [sys.executable, "-c", "pass"]}),
        encoding="utf-8",
    )

    for argv in (
        ["run", "--backend", "quantum", "--", sys.executable, "-c", "pass"],
        ["resume", run.id, "--backend", "quantum"],
        ["doctor", "--backend", "quantum"],
        ["doctor", "--smoke", "--backend", "quantum"],
        ["analyze", run.id, "--backend", "quantum"],
    ):
        with pytest.raises(SystemExit) as stopped:
            cli.main(argv)
        message = str(stopped.value.code)
        assert "\n" not in message and "Traceback" not in message
        assert "quantum" in message and "directml, cpu" in message

    assert cli.main(["run", "--detach", "--backend", "quantum", "--", sys.executable, "x.py"]) == 1
    err = capsys.readouterr().err.strip()
    assert "\n" not in err and "quantum" in err and "directml, cpu" in err

    assert (
        cli.main(
            ["run", "--detach", "--json", "--backend", "quantum", "--", sys.executable, "x.py"]
        )
        == 1
    )
    captured = capsys.readouterr()
    payload = json.loads(captured.out)
    assert payload["error"]["kind"] == "error"
    assert (
        "quantum" in payload["error"]["message"] and "directml, cpu" in payload["error"]["message"]
    )


def test_unavailable_strict_backend_lists_available_backends_without_traceback(
    store, fake_backends
):
    with pytest.raises(backends.BackendUnavailable) as exc_info:
        backends.resolve("rocm", strict=True)
    assert "available: directml, cpu" in str(exc_info.value)

    with pytest.raises(KeyError) as key_info:
        backends.resolve("quantum")
    assert "available in this environment: directml, cpu" in str(key_info.value)

    with pytest.raises(SystemExit) as stopped:
        cli.main(["run", "--backend", "rocm", "--strict", "--", sys.executable, "-c", "pass"])
    message = str(stopped.value.code)
    assert "\n" not in message and "Traceback" not in message
    assert "rocm" in message and "directml, cpu" in message

    run = tt.init(project="p", argv=[])
    run.finish()
    run.paths.launch_json.write_text(
        json.dumps({"command": [sys.executable, "-c", "pass"], "strict_device": True}),
        encoding="utf-8",
    )
    with pytest.raises(SystemExit) as resumed:
        cli.main(["resume", run.id, "--backend", "rocm"])
    resumed_msg = str(resumed.value.code)
    assert "\n" not in resumed_msg and "rocm" in resumed_msg and "directml, cpu" in resumed_msg
