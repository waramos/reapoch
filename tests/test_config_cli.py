"""Layered settings commands, exercised without launching child training jobs."""

import json
import os
import tomllib
from pathlib import Path

import pytest

from training_tracker import settings
from training_tracker.launcher import config_cli
from training_tracker.launcher.cli import main


def test_home_path_is_the_full_path_alone_for_scripts(store, capsys):
    assert main(["home", "--path"]) == 0
    assert capsys.readouterr().out == f"{store}\n"


@pytest.mark.parametrize(
    ("command", "said"),
    [
        (["log-entry", "--help"], ["as a Markdown file", "docs/log/", "never replaced"]),
        (["doctor", "--help"], ["the GPU included"]),
    ],
)
def test_help_says_what_a_command_writes_or_starts(command, said, capsys):
    with pytest.raises(SystemExit):
        main(command)
    text = " ".join(capsys.readouterr().out.split())
    assert all(phrase in text for phrase in said)


def test_set_get_unset_and_show(capsys):
    assert main(["config", "set", "capture.telemetry", "false"]) == 0
    assert settings.load().get("capture.telemetry") is False
    assert "capture.telemetry = false" in capsys.readouterr().out, "it says what it set"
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


def test_workspace_roots_are_set_like_any_machine_setting(monkeypatch, tmp_path):
    roots = [str(tmp_path / "ml"), str(tmp_path / "more")]
    assert main(["config", "set", "projects.roots", json.dumps(roots)]) == 0
    assert settings.load().get("projects.roots") == roots
    data = tomllib.loads(settings.global_config_path().read_text(encoding="utf-8"))
    assert data == {"projects": {"roots": roots}}

    # Inside a project it is a machine setting: the local file, never tt.toml.
    project = tmp_path / "project"
    project.mkdir()
    monkeypatch.setenv("TT_PROJECT_DIR", str(project))
    with pytest.raises(SystemExit, match="never tt.toml"):
        main(["config", "set", "projects.roots", json.dumps(roots), "--project"])
    assert main(["config", "set", "projects.roots", json.dumps(roots[:1])]) == 0
    assert (project / "tt.local.toml").is_file() and not (project / "tt.toml").exists()
    assert settings.load().get("projects.roots") == roots[:1]
    with pytest.raises(SystemExit, match="must be a list of directories"):
        main(["config", "set", "projects.roots", "D:/ml"])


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

    monkeypatch.setattr(config_cli, "run_git", lambda *a, **k: Result())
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


def test_trust_commands_distinguish_no_change(monkeypatch, tmp_path, capsys):
    monkeypatch.setenv("TT_PROJECT_DIR", str(tmp_path))
    for command, message in (
        ("untrust", "was not approved"),
        ("trust", "Approved this project directory"),
        ("trust", "already approved"),
        ("untrust", "Withdrew approval"),
        ("untrust", "was not approved"),
    ):
        assert main(["config", command]) == 0
        assert message in capsys.readouterr().out


def test_gc_help_and_templates_explain_zero_retention(capsys):
    with pytest.raises(SystemExit) as error:
        main(["gc", "--help"])
    assert error.value.code == 0
    help_text = " ".join(capsys.readouterr().out.split())
    assert "0 keeps none for being new" in help_text
    assert "[checkpoints] keep_last = 0, which keeps every checkpoint during training" in help_text
    global_template = settings.template("global")
    checkpoint_section = global_template.split("# [checkpoints]", 1)[1].split("# [gc]", 1)[0]
    gc_section = global_template.split("# [gc]", 1)[1].split("# [ui]", 1)[0]
    assert "0 keeps every checkpoint" in checkpoint_section
    assert "0 keeps none for being new" in gc_section
    assert "0 keeps every checkpoint during training" in settings.template("project")


def test_unset_distinguishes_absent_key_and_leaves_other_settings(capsys):
    path = settings.global_config_path()
    main(["config", "unset", "capture.telemetry"])
    assert "capture.telemetry was not set" in capsys.readouterr().out
    assert not path.exists()
    path.write_text("[capture]\npackages = false\ntelemetry = false\n", encoding="utf-8")
    main(["config", "unset", "capture.telemetry"])
    assert "was not set" not in capsys.readouterr().out
    previous = path.read_bytes()
    main(["config", "unset", "capture.telemetry"])
    assert "capture.telemetry was not set" in capsys.readouterr().out
    assert path.read_bytes() == previous
    assert settings.load().get("capture.packages") is False


def test_validate_prints_each_warning_once(store, capsys):
    settings.global_config_path().write_text(
        '[capture]\ntelemetry = "invalid"\nunknown_key = true\n', encoding="utf-8"
    )
    warnings = settings.load(refresh=True, quiet=True).warnings
    assert len(warnings) == 2
    assert main(["config", "validate"]) == 1
    captured = capsys.readouterr()
    assert captured.err == ""
    for warning in warnings:
        assert (captured.out + captured.err).count(warning) == 1


@pytest.mark.parametrize("source", ["default", "global", "local", "environment"])
@pytest.mark.parametrize("json_output", [False, True])
def test_show_effective_store_and_origin(monkeypatch, tmp_path, capsys, source, json_output):
    home = tmp_path / "home"
    home.mkdir()
    monkeypatch.setattr(Path, "home", classmethod(lambda cls: home))
    monkeypatch.delenv("TT_HOME", raising=False)
    expected = home / ".training-tracker"
    if source != "default":
        settings.global_config_path().write_text('store = "global-store"\n', encoding="utf-8")
        expected = settings.global_config_path().parent / "global-store"
    if source == "local":
        monkeypatch.setenv("TT_PROJECT_DIR", str(tmp_path))
        (tmp_path / "tt.local.toml").write_text('store = "local-store"\n', encoding="utf-8")
        settings.trust_project(tmp_path)
        expected = tmp_path / "local-store"
    if source == "environment":
        expected = tmp_path / "env-store"
        monkeypatch.setenv("TT_HOME", str(expected))
    assert settings.load(quiet=True).store() == expected
    file_value = settings.load(quiet=True).get("store")
    args = ["--json"] if json_output else []
    assert main(["config", "show", "--origin", *args]) == 0
    output = capsys.readouterr().out
    display = str(expected).replace(str(home), "~")
    if json_output:
        payload = json.loads(output)
        assert payload["values"]["store"] == display
        assert payload["sources"]["store"] == source
        main(["config", "show", "--json"])
        assert json.loads(capsys.readouterr().out)["store"] == display
    else:
        line = next(line for line in output.splitlines() if line.startswith("store ="))
        assert line == f"store = {json.dumps(display)} ({source})"
    assert settings.load(quiet=True).get("store") == file_value, "display must not mutate settings"


def test_config_show_lists_energy_use(capsys):
    assert main(["config", "show"]) == 0
    assert 'use = "personal"' in capsys.readouterr().out


def test_machine_settings_are_not_written_where_git_cannot_be_asked(monkeypatch, tmp_path):
    monkeypatch.setenv("TT_PROJECT_DIR", str(tmp_path))
    (tmp_path / ".git").mkdir()
    monkeypatch.setattr(settings, "run_git", lambda *a, **k: None)
    settings._TRACKED.clear()
    local = tmp_path / "tt.local.toml"
    with pytest.raises(ValueError, match="git could not be asked"):
        config_cli.approval_needed("local", local, "store")
    # A portable setting is one a committed file may hold, and is not refused.
    assert config_cli.approval_needed("local", local, "project") is False
    with pytest.raises(SystemExit, match="git could not be asked"):
        main(["config", "init", "--local"])
    assert not local.exists() and not settings.is_trusted(tmp_path)
    settings._TRACKED.clear()
