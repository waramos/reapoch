"""Layered settings commands, exercised without launching child training jobs."""

import json
import os
import tomllib

import pytest

from training_tracker import settings
from training_tracker.launcher import config_cli
from training_tracker.launcher.cli import main


def test_set_get_unset_and_show(capsys):
    assert main(["config", "set", "capture.telemetry", "false"]) == 0
    assert settings.load().get("capture.telemetry") is False
    capsys.readouterr()
    main(["config", "get", "capture.telemetry"])
    assert capsys.readouterr().out.strip() == "false"
    main(["config", "show", "--json", "--origin"])
    payload = json.loads(capsys.readouterr().out)
    assert payload["sources"]["capture.telemetry"] == "global"
    main(["config", "unset", "capture.telemetry"])
    assert settings.load().get("capture.telemetry") is True
    with pytest.raises(SystemExit, match="unknown setting"):
        main(["config", "get", "unknown"])


def test_machine_key_targets_local_and_trusts_project(monkeypatch, tmp_path):
    monkeypatch.setenv("TT_PROJECT_DIR", str(tmp_path))
    main(["config", "set", "datasets.toy", "data"])
    assert settings.is_trusted(tmp_path)
    assert settings.load().get("datasets.toy") == str(tmp_path / "data")
    with pytest.raises(SystemExit, match="never tt.toml"):
        main(["config", "set", "store", "private", "--project"])
    main(["config", "untrust"])
    assert not settings.is_trusted(tmp_path)
    assert settings.load().section("datasets") == {}
    main(["config", "trust"])
    assert settings.is_trusted(tmp_path)


@pytest.mark.parametrize(
    "key,value", [("capture.telemetry", "7"), ("ui.accent", "red"), ("missing", "1")]
)
def test_invalid_values_do_not_write(key, value):
    with pytest.raises(SystemExit):
        main(["config", "set", key, value])
    assert not settings.global_config_path().exists()


@pytest.mark.parametrize(
    "text,expected",
    [
        ("venv:env", {"venv": "env"}),
        ("python:python", {"python": "python"}),
        ("pixi:cpu@pixi.toml", {"pixi": "cpu", "manifest": "pixi.toml"}),
    ],
)
def test_environment_shorthand(text, expected):
    main(["config", "set", "backends.environments.cpu", text])
    data = tomllib.loads(settings.global_config_path().read_text())
    assert data["backends"]["environments"]["cpu"] == expected


def test_init_keeps_existing_content_and_ignores_local(monkeypatch, tmp_path):
    monkeypatch.setenv("TT_PROJECT_DIR", str(tmp_path))
    (tmp_path / ".git").mkdir()

    class Result:
        returncode = 1

    monkeypatch.setattr(config_cli.subprocess, "run", lambda *a, **k: Result())
    main(["config", "init", "--local"])
    assert (tmp_path / ".gitignore").read_text() == "tt.local.toml\n"
    assert settings.is_trusted(tmp_path)
    path = tmp_path / "tt.local.toml"
    path.write_text("# preserved\n")
    main(["config", "init", "--local"])
    assert path.read_text() == "# preserved\n"


def test_show_names_the_layer_of_an_environment_entry(capsys):
    main(["config", "set", "backends.environments.cpu", "venv:envs/cpu"])
    main(["config", "set", "datasets.toy", "data"])
    capsys.readouterr()
    main(["config", "show", "--origin"])
    lines = capsys.readouterr().out.splitlines()
    (environment,) = [line for line in lines if line.startswith("backends.environments.cpu.venv")]
    (dataset,) = [line for line in lines if line.startswith("datasets.toy")]
    assert environment.endswith("(global)") and dataset.endswith("(global)")
    assert [line for line in lines if line.startswith("capture.telemetry ")][0].endswith(
        "(default)"
    )


MACHINE_SETTINGS = 'store = "elsewhere"\n[backends.environments]\ncpu = { python = "./planted" }\n'


def test_a_local_file_that_was_already_there_is_never_approved_as_a_side_effect(
    monkeypatch, tmp_path, capsys
):
    """A local file may arrive inside a downloaded project. Only `tt config trust` approves it."""
    monkeypatch.setenv("TT_PROJECT_DIR", str(tmp_path))
    path = tmp_path / "tt.local.toml"
    path.write_text(MACHINE_SETTINGS, encoding="utf-8")

    assert main(["config", "init", "--local"]) == 0
    assert "has not been approved" in capsys.readouterr().out
    assert not settings.is_trusted(tmp_path)

    for arguments in (["datasets.toy", "data"], ["store", "runs", "--local"]):
        with pytest.raises(SystemExit, match="has not been approved"):
            main(["config", "set", *arguments])
        assert not settings.is_trusted(tmp_path)
    assert path.read_text(encoding="utf-8") == MACHINE_SETTINGS
    loaded = settings.load(refresh=True, quiet=True)
    assert loaded.get("store") is None and loaded.get("backends.environments") == {}

    # A portable setting can still be written there; it approves nothing.
    assert main(["config", "set", "capture.telemetry", "false", "--local"]) == 0
    assert not settings.is_trusted(tmp_path)
    assert settings.load(refresh=True, quiet=True).get("backends.environments") == {}

    assert main(["config", "trust"]) == 0
    assert settings.load(refresh=True, quiet=True).get("store") == str(tmp_path / "elsewhere")
    assert main(["config", "set", "datasets.toy", "data"]) == 0


def test_validate_and_path(store, capsys):
    main(["config", "set", "datasets.toy", "missing"])
    assert main(["config", "validate"]) == 1
    assert "datasets.toy: path does not exist" in capsys.readouterr().out
    main(["config", "path"])
    assert "config dir:" in capsys.readouterr().out
    main(["config", "unset", "datasets.toy"])
    assert main(["config", "validate"]) == 0
    assert main(["gc", "--json"]) == 0


def test_rm_resets_trash_age(store):
    from training_tracker import init

    run = init(argv=[])
    run.finish()
    os.utime(run.dir, (1, 1))
    assert main(["rm", run.id]) == 0
    assert (store / "trash" / run.id).stat().st_mtime > 1
