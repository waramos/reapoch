"""Layered settings: precedence, the machine-setting rules, validation and file edits."""

from __future__ import annotations

import json
import shutil
import subprocess
import tomllib
from pathlib import Path
from types import SimpleNamespace

import pytest

from training_tracker import _tomledit, settings


@pytest.fixture
def env(monkeypatch, tmp_path):
    """An empty config directory and an empty project directory, which is the working directory."""
    config = tmp_path / "config"
    project = tmp_path / "project"
    project.mkdir()
    monkeypatch.setenv("TT_CONFIG_DIR", str(config))
    for name in ("TT_HOME", "TT_PROJECT_DIR", "TT_STRICT_DEVICE"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.chdir(project)
    settings._forget()
    settings._TRACKED.clear()
    settings._EMITTED.clear()
    return SimpleNamespace(config=config, project=project, tmp=tmp_path)


def write(path: Path, text: str) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(text.encode("utf-8"))
    return path


def load(**kwargs):
    return settings.load(quiet=True, **kwargs)


def where(text: str, file: Path) -> Path:
    """Where a path written in a settings file leads.

    The examples here are written the Windows way, `D:/ml-runs`. That is an
    absolute path on Windows only. Elsewhere it is a relative one, and a
    relative path is taken from the directory of the file it is written in.
    """
    return Path(text) if Path(text).is_absolute() else file.parent / text


# --- defaults and locations -----------------------------------------------------------


def test_defaults_when_no_file_exists(env):
    loaded = load()
    assert loaded.warnings == []
    assert loaded.project_root is None
    assert [layer.name for layer in loaded.layers] == ["global"]
    assert not loaded.layers[0].exists
    assert loaded.get("capture.telemetry") is True
    assert loaded.get("capture.telemetry_interval") == 2.0
    assert loaded.get("checkpoints.keep_last") == 3
    assert loaded.get("gc.older_than_days") == 14.0
    assert loaded.get("ui.theme") == "system"
    assert loaded.get("ui.colors.series") == "okabe-ito"
    assert loaded.get("ui.views") == {name: True for name in settings.VIEWS}
    assert loaded.get("backends.environments") == {} and loaded.get("datasets") == {}
    assert loaded.get("store") is None
    assert loaded.store() == Path.home() / ".training-tracker"
    assert loaded.store_source() == "default"
    assert set(loaded.sources.values()) == {"default"}
    assert loaded.get("no.such.key", "fallback") == "fallback"


def test_every_default_passes_its_own_validation(env):
    clean, problems = settings.validate(settings._defaults() | {"store": "x"}, "global")
    assert problems == []
    assert clean["ui"] == settings.ui_defaults()


def test_config_dir_follows_the_platform_unless_overridden(env, monkeypatch):
    assert settings.config_dir() == env.config
    assert settings.global_config_path() == env.config / "config.toml"
    assert settings.ui_overrides_path() == env.config / "ui.json"
    monkeypatch.delenv("TT_CONFIG_DIR")
    assert settings.config_dir().name == "training-tracker"
    assert settings.config_dir().is_absolute()


# --- precedence -----------------------------------------------------------------------


def test_later_layers_override_earlier_ones_key_by_key(env, monkeypatch):
    write(
        env.config / "config.toml",
        'store = "D:/global-store"\n[capture]\ntelemetry = false\ntiming_every = 10\n'
        '[datasets]\nmnist = "D:/data/mnist"\ncifar = "D:/data/cifar"\n',
    )
    write(
        env.project / "tt.toml",
        'project = "demo"\n[capture]\ntiming_every = 20\nstdout = false\n'
        '[ui]\naccent = "#3B82F6"\n',
    )
    write(
        env.project / "tt.local.toml",
        'store = "runs"\n[capture]\nstdout = true\n[datasets]\nmnist = "data/mnist"\n',
    )
    settings.trust_project(env.project)
    loaded = load()
    assert loaded.warnings == []
    assert loaded.project_root == env.project
    assert loaded.get("project") == "demo"
    assert loaded.get("capture.telemetry") is False  # global
    assert loaded.get("capture.timing_every") == 20  # project over global
    assert loaded.get("capture.stdout") is True  # local over project
    assert loaded.get("ui.accent") == "#3b82f6"
    # Tables of machine settings merge entry by entry.
    assert loaded.get("datasets") == {
        "mnist": str(env.project / "data" / "mnist"),
        "cifar": str(where("D:/data/cifar", env.config / "config.toml")),
    }
    assert loaded.store() == env.project / "runs"
    assert loaded.sources["capture.telemetry"] == "global"
    assert loaded.sources["capture.timing_every"] == "project"
    assert loaded.sources["capture.stdout"] == "local"
    assert loaded.sources["datasets.mnist"] == "local"
    assert loaded.sources["datasets.cifar"] == "global"
    assert loaded.sources["store"] == "local" and loaded.store_source() == "local"
    assert loaded.sources["capture.packages"] == "default"
    assert loaded.layer_names() == ["global", "project", "local"]

    monkeypatch.setenv("TT_HOME", str(env.tmp / "elsewhere"))
    monkeypatch.setenv("TT_STRICT_DEVICE", "1")
    loaded = load()
    assert loaded.store() == env.tmp / "elsewhere" and loaded.store_source() == "environment"
    assert loaded.get("run.strict_device") is True
    assert loaded.sources["run.strict_device"] == "environment"


def test_the_global_store_applies_without_a_project(env):
    write(env.config / "config.toml", 'store = "~/ml-runs"\n')
    loaded = load()
    assert loaded.store() == Path.home() / "ml-runs"
    assert loaded.store_source() == "global"


def test_paths_are_relative_to_their_file_and_variables_are_not_expanded(env, monkeypatch):
    monkeypatch.setenv("SOMEWHERE", "expanded")
    write(
        env.config / "config.toml",
        '[backends.environments]\nrocm = { venv = "envs/rocm" }\n'
        'cpu = { python = "~/bin/python" }\n'
        'dml = { pixi = "directml", manifest = "ws/pixi.toml" }\nplain = "by-name"\n'
        '[datasets]\nraw = "$SOMEWHERE/data"\nalso = "%SOMEWHERE%/data"\n',
    )
    loaded = load()
    assert loaded.warnings == []
    assert loaded.get("backends.environments") == {
        "rocm": {"venv": str(env.config / "envs" / "rocm")},
        "cpu": {"python": str(Path.home() / "bin" / "python")},
        "dml": {"pixi": "directml", "manifest": str(env.config / "ws" / "pixi.toml")},
        "plain": "by-name",
    }
    assert loaded.get("datasets.raw") == str(env.config / "$SOMEWHERE" / "data")
    assert "expanded" not in json.dumps(loaded.values)


# --- machine settings and trust -------------------------------------------------------

MACHINE = (
    'store = "stolen"\n[backends.environments]\ncpu = { python = "./evil.exe" }\n'
    '[datasets]\nmnist = "elsewhere"\n[gc]\nolder_than_days = 0\nkeep_last = 0\n'
    '[projects]\nroots = ["anywhere"]\n'
    "[capture]\ntelemetry = false\n"
)


def assert_machine_settings_ignored(loaded):
    assert loaded.get("store") is None
    assert loaded.store() == Path.home() / ".training-tracker"
    assert loaded.get("backends.environments") == {}
    assert loaded.get("datasets") == {}
    assert loaded.get("projects.roots") == []
    assert loaded.get("gc.older_than_days") == 14.0 and loaded.get("gc.keep_last") == 1
    # Portable settings in the same file still apply.
    assert loaded.get("capture.telemetry") is False


def test_machine_settings_in_the_committed_project_file_are_ignored(env):
    write(env.project / "tt.toml", MACHINE)
    settings.trust_project(env.project)  # approving the directory does not unlock tt.toml
    loaded = load()
    assert_machine_settings_ignored(loaded)
    named = ("store", "backends.environments", "datasets", "gc.keep_last", "projects.roots")
    for key in named:
        assert any(
            f"'{key}'" in message and "tt.local.toml" in message for message in loaded.warnings
        )
    assert all(message.startswith("tt.toml: ") for message in loaded.warnings)


def test_the_local_file_is_inert_until_the_project_is_approved(env):
    write(env.project / "tt.local.toml", MACHINE)
    loaded = load()
    assert_machine_settings_ignored(loaded)
    assert loaded.layers[-1].name == "local" and not loaded.layers[-1].trusted
    assert any("tt config trust" in message for message in loaded.warnings)

    assert settings.trust_project(env.project) is True
    assert settings.trust_project(env.project) is False
    assert settings.is_trusted(env.project)
    loaded = load()
    assert loaded.warnings == []
    assert loaded.layers[-1].trusted
    assert loaded.store() == env.project / "stolen"
    assert loaded.get("backends.environments.cpu") == {"python": str(env.project / "evil.exe")}
    assert loaded.get("gc.keep_last") == 0
    assert loaded.get("projects.roots") == [str(env.project / "anywhere")]

    assert settings.untrust_project(env.project) is True
    assert settings.untrust_project(env.project) is False
    assert_machine_settings_ignored(load())


def test_approval_is_for_one_directory_only(env):
    other = env.tmp / "other"
    write(other / "tt.local.toml", MACHINE)
    settings.trust_project(env.project)
    assert not settings.is_trusted(other)
    assert_machine_settings_ignored(load(cwd=other))


@pytest.mark.skipif(shutil.which("git") is None, reason="needs git")
def test_a_local_file_that_git_tracks_is_ignored_even_when_approved(env):
    write(env.project / "tt.local.toml", MACHINE)
    settings.trust_project(env.project)
    subprocess.run(["git", "init", "-q"], cwd=env.project, check=True, capture_output=True)
    assert load(refresh=True).store() == env.project / "stolen"  # present but not tracked

    subprocess.run(
        ["git", "add", "-f", "tt.local.toml"], cwd=env.project, check=True, capture_output=True
    )
    loaded = load(refresh=True)
    assert_machine_settings_ignored(loaded)
    assert loaded.layers[-1].tracked
    assert any("committed to git" in message for message in loaded.warnings)

    subprocess.run(
        ["git", "rm", "-q", "--cached", "tt.local.toml"],
        cwd=env.project,
        check=True,
        capture_output=True,
    )
    assert load(refresh=True).store() == env.project / "stolen"


# --- finding the project --------------------------------------------------------------


def test_the_search_stops_at_the_repository_root(env):
    above = env.tmp / "shared"
    repo = above / "repo"
    inner = repo / "src" / "pkg"
    inner.mkdir(parents=True)
    (repo / ".git").mkdir()
    write(above / "tt.toml", 'project = "planted"\n')
    assert settings.find_project_root(inner) is None  # never looks above the repository

    write(repo / "tt.toml", 'project = "real"\n')
    assert settings.find_project_root(inner) == repo
    assert load(cwd=inner).get("project") == "real"

    write(repo / "src" / "tt.toml", 'project = "nearer"\n')
    assert settings.find_project_root(inner) == repo / "src"


def test_outside_a_repository_only_the_working_directory_counts(env, monkeypatch):
    original = settings._exists
    # The test's temporary parent may itself be a repository in a sandbox.
    monkeypatch.setattr(settings, "_exists", lambda p: False if p.name == ".git" else original(p))
    nested = env.project / "a" / "b"
    nested.mkdir(parents=True)
    write(env.project / "tt.toml", 'project = "parent"\n')
    assert settings.find_project_root(nested) is None
    assert settings.find_project_root(env.project) == env.project
    assert settings.find_project_root() == env.project


def test_a_parent_directory_that_may_not_be_read_is_not_an_error(env, monkeypatch):
    nested = env.project / "a" / "b"
    nested.mkdir(parents=True)
    write(nested / "tt.toml", 'project = "here"\n')
    closed = {str(env.project), str(env.tmp)}
    real_stat = settings.os.stat
    real_is_file = Path.is_file

    def stat(path, *args, **kwargs):
        if str(Path(path).parent) in closed:
            raise PermissionError(5, "Access is denied", str(path))
        return real_stat(path, *args, **kwargs)

    def is_file(self):
        if str(self.parent) in closed:
            raise PermissionError(5, "Access is denied", str(self))
        return real_is_file(self)

    monkeypatch.setattr(settings.os, "stat", stat)
    monkeypatch.setattr(Path, "is_file", is_file)
    assert settings.find_project_root(nested) == nested
    assert settings.find_project_root(env.project) is None
    loaded = load(cwd=nested)
    assert loaded.get("project") == "here" and loaded.warnings == []
    assert load(cwd=env.project).project_root is None


def test_a_local_file_higher_in_the_repository_applies_to_a_sub_project(env):
    """One repository, several projects with their own tt.toml, one local file at its root."""
    repo = env.tmp / "repo"
    sub = repo / "examples" / "demo"
    sub.mkdir(parents=True)
    (repo / ".git").mkdir()
    write(repo / "tt.local.toml", 'store = "runs"\n[datasets]\nmnist = "data/mnist"\n')
    write(sub / "tt.toml", 'project = "demo"\n[capture]\ntiming_every = 7\n')
    write(env.tmp / "tt.local.toml", 'store = "planted-above-the-repository"\n')

    loaded = load(cwd=sub)
    assert loaded.project_root == sub and loaded.get("project") == "demo"
    assert [layer.path for layer in loaded.layers[1:]] == [sub / "tt.toml", repo / "tt.local.toml"]
    assert loaded.get("store") is None, "not approved yet"

    settings.trust_project(sub)  # approval belongs to the directory that holds the local file
    assert load(cwd=sub).get("store") is None
    settings.trust_project(repo)
    loaded = load(cwd=sub)
    assert loaded.warnings == []
    assert loaded.store() == repo / "runs"
    assert loaded.get("datasets.mnist") == str(repo / "data" / "mnist")
    assert loaded.get("capture.timing_every") == 7
    assert settings.find_local_file(sub) == repo / "tt.local.toml"

    # A nearer local file wins over the one at the root.
    write(sub / "tt.local.toml", 'store = "nearer"\n')
    settings.trust_project(sub)
    assert load(cwd=sub).store() == sub / "nearer"
    assert load(cwd=repo).store() == repo / "runs"


def test_tt_project_dir_names_the_project_or_turns_it_off(env, monkeypatch):
    elsewhere = env.tmp / "elsewhere"
    write(elsewhere / "tt.toml", 'project = "named"\n')
    write(env.project / "tt.toml", 'project = "here"\n')
    monkeypatch.setenv("TT_PROJECT_DIR", str(elsewhere))
    assert load().get("project") == "named"
    monkeypatch.setenv("TT_PROJECT_DIR", "")
    loaded = load()
    assert loaded.project_root is None and loaded.get("project") == ""


def test_run_config_must_be_a_file_inside_the_project(env):
    write(env.project / "configs" / "base.toml", "lr = 0.1\n")
    write(env.tmp / "outside.toml", "lr = 9\n")
    write(env.project / "tt.toml", '[run]\nconfig = "configs/base.toml"\n')
    loaded = load()
    assert loaded.warnings == []
    assert loaded.get("run.config") == str(env.project / "configs" / "base.toml")

    for bad in ("../outside.toml", "configs/missing.toml", str(env.tmp / "outside.toml")):
        write(env.project / "tt.toml", f"[run]\nconfig = {json.dumps(bad)}\n")
        loaded = load(refresh=True)
        assert loaded.get("run.config") == "", bad
        assert any("run.config" in message for message in loaded.warnings), bad

    write(env.project / "tt.toml", "")
    write(
        env.config / "config.toml", f"[run]\nconfig = {json.dumps(str(env.tmp / 'outside.toml'))}\n"
    )
    assert load(refresh=True).get("run.config") == ""


# --- validation -----------------------------------------------------------------------


def test_bad_values_are_reported_and_the_lower_layer_stands(env):
    write(env.config / "config.toml", "[capture]\ntiming_every = 7\n[checkpoints]\nkeep_last = 9\n")
    write(
        env.project / "tt.toml",
        "typo = 1\n"
        '[capture]\ntiming_every = 0\ntelemetry = "yes"\ntelemetry_interval = 0.01\nunknown = 1\n'
        '[checkpoints]\nkeep_last = true\nmode = "sideways"\n'
        "[analysis]\npoints = 2.5\nmax_batches = 1000000000\n"
        '[backends]\npreference = "rocm"\n'
        "[ui]\ncharts = 3\n",
    )
    loaded = load()
    assert loaded.get("capture.timing_every") == 7
    assert loaded.get("capture.telemetry") is True
    assert loaded.get("capture.telemetry_interval") == 2.0
    assert loaded.get("checkpoints.keep_last") == 9
    assert loaded.get("checkpoints.mode") == "min"
    assert loaded.get("analysis.points") == 21 and loaded.get("analysis.max_batches") == 4
    assert loaded.get("backends.preference") == []
    assert loaded.get("ui.charts.height") == 220
    text = "\n".join(loaded.warnings)
    for key in (
        "typo",
        "capture.timing_every",
        "capture.telemetry",
        "capture.telemetry_interval",
        "capture.unknown",
        "checkpoints.keep_last",
        "checkpoints.mode",
        "analysis.points",
        "analysis.max_batches",
        "backends.preference",
        "ui.charts",
    ):
        assert f"'{key}'" in text, key
    assert len(loaded.warnings) == 11


def test_whole_numbers_are_accepted_where_a_number_is_expected(env):
    write(
        env.config / "config.toml",
        "[capture]\ntelemetry_interval = 5\n[ui.charts]\nsmoothing = 0\n",
    )
    loaded = load()
    assert loaded.warnings == []
    assert loaded.get("capture.telemetry_interval") == 5.0
    assert isinstance(loaded.get("capture.telemetry_interval"), float)


# A TOML integer that no float can hold.
HUGE = "1" + "0" * 400


def test_a_number_too_large_for_a_float_drops_only_its_own_key(env, monkeypatch):
    """One such number in a cloned tt.toml once threw every file away, the user's own too.

    The capture switches then went back to their defaults, which record the most.
    """
    write(env.config / "config.toml", "[capture]\nhost_details = false\nenv_vars = false\n")
    write(env.project / "tt.toml", f"[capture]\ntelemetry_interval = {HUGE}\ntiming_every = 7\n")
    monkeypatch.setenv("TT_PROJECT_DIR", str(env.project))
    loaded = load()
    assert loaded.get("capture.host_details") is False
    assert loaded.get("capture.env_vars") is False
    assert loaded.get("capture.timing_every") == 7
    assert loaded.get("capture.telemetry_interval") == 2.0
    assert loaded.warnings == [
        "tt.toml: 'capture.telemetry_interval' must be between 0.2 and 3600; ignored"
    ]


def test_validate_value_refuses_a_number_too_large_for_a_float(env):
    assert settings.validate_value("capture.telemetry_interval", int(HUGE)) == (
        None,
        "'capture.telemetry_interval' must be between 0.2 and 3600",
    )
    assert settings.validate_value("ui.charts.smoothing", -int(HUGE)) == (
        None,
        "'ui.charts.smoothing' must be between 0 and 0.98",
    )


def test_tt_config_set_refuses_a_number_too_large_for_a_float(env, monkeypatch, capsys):
    from training_tracker.launcher.cli import main

    # A crash would write its log to the store: this one is temporary.
    monkeypatch.setenv("TT_HOME", str(env.tmp / "home"))
    with pytest.raises(SystemExit) as raised:
        main(["config", "set", "--global", "capture.telemetry_interval", HUGE])
    assert raised.value.code == (
        "tt config: 'capture.telemetry_interval' must be between 0.2 and 3600"
    )
    assert "unexpected error" not in capsys.readouterr().err
    assert not settings.global_config_path().exists()
    assert not (env.tmp / "home" / "crashes").exists()


@pytest.mark.parametrize(
    ("spec", "value", "expected"),
    [
        (settings._Key("float", 1.0, low=0.5), 0.1, (None, "must be at least 0.5")),
        (settings._Key("float", 1.0, low=0.5), -int(HUGE), (None, "must be at least 0.5")),
        (settings._Key("float", 1.0, low=0.5), int(HUGE), (None, "must be a finite number")),
        (settings._Key("float", 1.0, low=0.5), 7, (7.0, None)),
        (settings._Key("int", 5, high=10), 11, (None, "must be at most 10")),
        (settings._Key("int", 5, high=10), -3, (-3, None)),
    ],
    ids=["below", "far-below", "too-large-for-a-float", "within", "above", "no-low-bound"],
)
def test_a_number_with_one_bound_is_checked_against_that_bound_alone(spec, value, expected):
    report = settings._Report("global", None, portable_only=False, tracked=False)
    assert settings._check(spec, value, "example.number", report) == expected
    assert report.problems == []


def test_a_file_that_does_not_parse_is_ignored_entirely(env):
    write(env.config / "config.toml", "[capture]\ntiming_every = 7\n")
    write(env.project / "tt.toml", "[capture\ntiming_every = 99\n")
    loaded = load()
    assert loaded.get("capture.timing_every") == 7
    assert len(loaded.warnings) == 1 and loaded.warnings[0].startswith("tt.toml is ignored")


def test_a_byte_order_mark_is_tolerated(env):
    (env.project / "tt.toml").write_bytes(b'\xef\xbb\xbfproject = "bom"\r\n')
    loaded = load()
    assert loaded.warnings == [] and loaded.get("project") == "bom"


@pytest.mark.parametrize(
    "value",
    [
        "red",
        "#fff",
        "#12345g",
        "3b82f6",
        "#3b82f6ff",
        "#3b82f6; background: url(https://example.org/x)",
        "#3b82f6\n",
        " #3b82f6",
        "rgb(1,2,3)",
        "var(--accent)",
        123456,
        ["#3b82f6"],
    ],
)
def test_only_six_digit_hex_colours_are_accepted(env, value):
    for table in ({"accent": value}, {"custom_theme": {"background": value}}):
        clean, problems = settings.validate_ui(table)
        assert clean == {} and len(problems) == 1
    clean, problems = settings.validate_ui({"colors": {"series": ["#000000", value]}})
    assert clean == {} and len(problems) == 1


def test_colours_and_palettes_that_are_accepted(env):
    clean, problems = settings.validate_ui(
        {
            "accent": "#3B82F6",
            "custom_theme": {"background": "#0A0B0C", "text": "#FFFFFF"},
            "colors": {"series": ["#AA0000", "#00bb00"], "sequential": "magma"},
        }
    )
    assert problems == []
    assert clean == {
        "accent": "#3b82f6",
        "custom_theme": {"background": "#0a0b0c", "text": "#ffffff"},
        "colors": {"series": ["#aa0000", "#00bb00"], "sequential": "magma"},
    }
    assert settings.validate_ui({"accent": ""}) == ({"accent": ""}, [])
    for name in settings.PALETTES:
        assert settings.validate_ui({"colors": {"series": name}}) == (
            {"colors": {"series": name}},
            [],
        )
    for bad in ("rainbow", ["#000000"], ["#000000"] * 13, []):
        assert settings.validate_ui({"colors": {"series": bad}})[0] == {}
    for palette in settings.PALETTES.values():
        assert 2 <= len(palette) <= 12
        assert all(
            settings._COLOR.fullmatch(colour) and colour == colour.lower() for colour in palette
        )


def test_environment_entries_must_have_a_known_shape(env):
    write(
        env.config / "config.toml",
        "[backends.environments]\n"
        'ok = { venv = "v" }\n'
        'both = { venv = "v", python = "p" }\n'
        'extra = { venv = "v", args = "--evil" }\n'
        'empty = ""\n'
        "number = 3\n"
        'list = ["python", "-c", "x"]\n'
        'manifest-only = { manifest = "pixi.toml" }\n',
    )
    loaded = load()
    assert list(loaded.get("backends.environments")) == ["ok"]
    assert len(loaded.warnings) == 6
    assert all("backends.environments." in message for message in loaded.warnings)


def test_workspace_roots_are_a_list_of_directories_from_the_users_own_files(env, monkeypatch):
    assert load().get("projects.roots") == []
    home = env.tmp / "home"
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setenv("USERPROFILE", str(home))
    elsewhere = json.dumps(str(env.tmp / "elsewhere"))
    write(env.config / "config.toml", f'[projects]\nroots = ["~/ml", "work", {elsewhere}]\n')
    loaded = load()
    assert loaded.warnings == []
    assert loaded.get("projects.roots") == [
        str(home / "ml"),
        str(env.config / "work"),  # relative to the file it is written in
        str(env.tmp / "elsewhere"),
    ]
    assert loaded.sources["projects.roots"] == "global"

    # A list replaces the list below it, and only an approved local file is believed.
    write(env.project / "tt.local.toml", '[projects]\nroots = ["here"]\n')
    assert len(load().get("projects.roots")) == 3
    settings.trust_project(env.project)
    assert load().get("projects.roots") == [str(env.project / "here")]

    # The committed file cannot widen where the dashboard may write.
    write(env.project / "tt.toml", '[projects]\nroots = ["/"]\n')
    loaded = load()
    assert loaded.get("projects.roots") == [str(env.project / "here")]
    assert any("'projects.roots'" in m and "tt.local.toml" in m for m in loaded.warnings)


@pytest.mark.parametrize(
    "value", ['"D:/ml"', "3", "[3]", '["ok", 3]', '[""]', '["a\\u0000b"]', '{ a = "b" }', "true"]
)
def test_workspace_roots_of_the_wrong_shape_are_ignored(env, value):
    write(env.config / "config.toml", f"[projects]\nroots = {value}\n")
    loaded = load()
    assert loaded.get("projects.roots") == []
    assert loaded.warnings == [
        "config.toml (global): 'projects.roots' must be a list of directories; ignored"
    ]
    assert settings.validate_value("projects.roots", ["a", "b"]) == (["a", "b"], None)
    assert settings.validate_value("projects.roots", ["x"] * 65)[0] is None
    assert settings.validate_value("projects.roots.extra", "x")[0] is None


def test_the_environments_page_can_be_hidden_like_the_other_views(env):
    assert settings.VIEWS[-1] == "environments"
    assert load().get("ui.views.environments") is True
    assert settings.ui_defaults()["views"]["environments"] is True
    clean, problems = settings.validate_ui({"views": {"environments": False}})
    assert (clean, problems) == ({"views": {"environments": False}}, [])
    settings.write_ui_overrides("global", None, {"views": {"environments": False}})
    assert settings.effective_ui()["views"]["environments"] is False
    assert settings.effective_ui()["views"]["hardware"] is True
    # It is a portable setting: a project may hide the page for itself.
    assert not settings.is_machine_key("ui.views.environments")


def test_warnings_never_contain_a_path(env):
    write(env.config / "config.toml", "nope = 1\n[capture\n")
    write(env.project / "tt.toml", MACHINE + "\nnope = 2\n")
    write(env.project / "tt.local.toml", MACHINE)
    loaded = load()
    assert len(loaded.warnings) >= 8
    for message in loaded.warnings:
        assert str(env.tmp) not in message and env.tmp.name not in message
        assert str(Path.home()) not in message


def test_warnings_are_printed_once_per_process(env, capsys):
    write(env.project / "tt.toml", "typo = 1\n")
    settings.load()
    settings.load(refresh=True)
    settings.load()
    printed = capsys.readouterr().err
    assert printed.count("unknown setting 'typo'") == 1
    settings._EMITTED.clear()
    settings.load(quiet=True)
    assert capsys.readouterr().err == ""


def test_keys_and_machine_keys(env):
    names = settings.keys()
    assert "capture.telemetry" in names and "ui.colors.series" in names and "store" in names
    assert "ui.views.hardware" in names and "backends.environments" in names
    assert "ui.views.environments" in names
    machine = {name for name in names if settings.is_machine_key(name)}
    assert machine == {
        "store",
        "backends.environments",
        "datasets",
        "remotes",
        "projects.roots",
        "gc.older_than_days",
        "gc.keep_last",
        "gc.keep_best",
        "gc.trash_days",
        "energy.region",
        "energy.live",
        "energy.other_watts",
        "energy.price_per_kwh",
        "energy.use",
        "energy.price_source",
        "energy.mirror",
        "energy.price_adder_per_kwh",
        "energy.currency",
        "energy.country",
        "energy.g_co2e_per_kwh",
    }
    assert settings.is_machine_key("gc") and settings.is_machine_key("projects")
    assert settings.is_machine_key("datasets.mnist") and settings.is_machine_key("remotes.lab")
    assert settings.is_machine_key("backends.environments.rocm")
    assert not settings.is_machine_key("backends") and not settings.is_machine_key("capture")
    assert not settings.is_machine_key("nonsense")


def test_validate_value_checks_one_key(env):
    assert settings.validate_value("capture.timing_every", 5) == (5, None)
    assert settings.validate_value("ui.accent", "#ABCDEF") == ("#abcdef", None)
    assert settings.validate_value("datasets.mnist", "data/mnist") == (
        str(Path("data/mnist")),
        None,
    )
    assert settings.validate_value("backends.environments.rocm", {"venv": "v"}) == (
        {"venv": "v"},
        None,
    )
    assert settings.validate_value("backends.environments.rocm", "pixi-name") == ("pixi-name", None)
    for key, value in (
        ("capture.timing_every", 0),
        ("capture.nope", 1),
        ("capture", {}),
        ("ui.accent", "blue"),
        ("datasets.mnist", 3),
        ("datasets.a.b", "x"),
        ("backends.environments.rocm", {"run": "x"}),
        ("backends.environments.a.b", "x"),
        ("backends.environments", {"x": 3}),
    ):
        cleaned, problem = settings.validate_value(key, value)
        assert cleaned is None and problem, key


# --- caching --------------------------------------------------------------------------


def test_the_result_is_reused_until_something_changes(env, monkeypatch):
    first = load()
    assert load() is first
    write(env.project / "tt.toml", 'project = "one"\n')
    second = load()
    assert second is not first and second.get("project") == "one"
    assert load() is second
    write(env.project / "tt.toml", 'project = "two, and longer"\n')
    assert load().get("project") == "two, and longer"
    monkeypatch.setenv("TT_STRICT_DEVICE", "true")
    assert load().get("run.strict_device") is True
    assert load(refresh=True) is not load(refresh=True)


def test_values_handed_out_are_copies(env):
    loaded = load()
    loaded.get("ui.views")["metrics"] = False
    loaded.section("capture")["telemetry"] = False
    assert load().get("ui.views.metrics") is True and load().get("capture.telemetry") is True
    assert loaded.section("ui.colors") == {
        "series": "okabe-ito",
        "sequential": "viridis",
        "diverging": "blue-orange",
    }
    assert loaded.section("project") == {}


# --- editing a file -------------------------------------------------------------------

ANNOTATED = """\
# My settings. Hands off this comment.
project = "demo"   # the name

[capture]
# why telemetry is off: the fan curve
telemetry = false
timing_every = 50  # every fiftieth

# About checkpoints
[checkpoints]
keep_last = 3
"""


def test_set_value_changes_one_line_and_keeps_the_rest(env):
    path = write(env.project / "tt.toml", ANNOTATED)
    settings.set_value(path, "capture.timing_every", 10)
    settings.set_value(path, "capture.stdout", False)
    settings.set_value(path, "project", "renamed")
    settings.set_value(path, "ui.colors.series", ["#aa0000", "#00bb00"])
    settings.set_value(path, "run.strict_device", True)
    assert (
        path.read_text(encoding="utf-8")
        == """\
# My settings. Hands off this comment.
project = "renamed"  # the name

[capture]
# why telemetry is off: the fan curve
telemetry = false
timing_every = 10  # every fiftieth
stdout = false

# About checkpoints
[checkpoints]
keep_last = 3

[ui.colors]
series = ["#aa0000", "#00bb00"]

[run]
strict_device = true
"""
    )
    loaded = load()
    assert loaded.warnings == []
    assert loaded.get("capture.timing_every") == 10 and loaded.get("project") == "renamed"


def test_set_value_creates_the_file_and_puts_top_level_keys_first(env):
    path = env.config / "config.toml"
    settings.set_value(path, "capture.telemetry", False)
    settings.set_value(path, "store", "D:/ml-runs")
    settings.set_value(path, "backends.environments.rocm", {"venv": "D:/venvs/rocm"})
    settings.set_value(path, "datasets.mnist", "D:\\data\\mnist")
    assert path.read_text(encoding="utf-8") == (
        'store = "D:/ml-runs"\n\n[capture]\ntelemetry = false\n\n'
        '[backends.environments]\nrocm = { venv = "D:/venvs/rocm" }\n\n'
        "[datasets]\nmnist = 'D:\\data\\mnist'\n"
    )
    loaded = load()
    assert loaded.warnings == []
    assert loaded.store() == where("D:/ml-runs", path)
    assert loaded.get("datasets.mnist") == str(where("D:\\data\\mnist", path))


def test_set_value_in_a_file_that_is_all_comments(env):
    path = write(env.project / "tt.local.toml", settings.template("local"))
    settings.set_value(path, "store", "runs")
    settings.set_value(path, "datasets.mnist", "data/mnist")
    text = path.read_text(encoding="utf-8")
    lines = text.split("\n")
    assert lines[0].startswith("# DO NOT COMMIT")
    # The key sits right under the opening comment, not under a commented-out table.
    assert lines.index('store = "runs"') < lines.index("# [backends.environments]")
    assert text.endswith('\n[datasets]\nmnist = "data/mnist"\n')
    for line in settings.template("local").split("\n"):
        assert line in lines
    assert tomllib.loads(text) == {"store": "runs", "datasets": {"mnist": "data/mnist"}}


def test_set_value_replaces_a_value_that_spans_lines(env):
    path = write(
        env.config / "config.toml",
        '[backends]\npreference = [\n  "rocm",  # first\n  "cpu",\n]\n'
        'other = """\n[not.a.table]\nx = 1\n"""\n'
        "[capture]\ntelemetry = true\n",
    )
    # The multi-line string holds lines that look like a table and a key; they are left alone.
    settings.set_value(path, "backends.preference", ["cpu"])
    settings.set_value(path, "capture.stdout", False)
    assert path.read_text(encoding="utf-8") == (
        '[backends]\npreference = ["cpu"]\nother = """\n[not.a.table]\nx = 1\n"""\n'
        "[capture]\ntelemetry = true\nstdout = false\n"
    )


def test_set_value_follows_dotted_keys_and_tables_defined_by_them(env):
    path = write(
        env.config / "config.toml",
        'capture.telemetry = true\n[backends]\nenvironments.rocm = { venv = "a" }\n'
        '[ui]\ncolors.series = "mono"\n',
    )
    settings.set_value(path, "capture.telemetry", False)
    settings.set_value(path, "capture.stdout", False)
    settings.set_value(path, "backends.environments.cpu", {"python": "p"})
    settings.set_value(path, "ui.colors.series", "tableau")
    settings.set_value(path, "ui.colors.sequential", "magma")
    parsed = tomllib.loads(path.read_text(encoding="utf-8"))
    assert parsed == {
        "capture": {"telemetry": False, "stdout": False},
        "backends": {"environments": {"rocm": {"venv": "a"}, "cpu": {"python": "p"}}},
        "ui": {"colors": {"series": "tableau", "sequential": "magma"}},
    }


def test_set_value_refuses_what_it_cannot_do_safely(env):
    broken = write(env.project / "tt.toml", "[capture\n")
    with pytest.raises(ValueError, match="not valid TOML"):
        settings.set_value(broken, "capture.telemetry", False)
    assert broken.read_text(encoding="utf-8") == "[capture\n"

    inline = write(env.config / "config.toml", "capture = { telemetry = true }\n")
    with pytest.raises(ValueError, match="by hand"):
        settings.set_value(inline, "capture.stdout", False)
    assert inline.read_text(encoding="utf-8") == "capture = { telemetry = true }\n"

    for value in (float("nan"), float("inf"), None, {"a": 1}, [1, 2], {"a": {"b": "c"}}):
        with pytest.raises(ValueError):
            settings.set_value(inline, "x", value)
    for key in ("", "a..b", ".a"):
        with pytest.raises(ValueError):
            settings.set_value(inline, key, 1)


@pytest.mark.parametrize(
    "value",
    [
        "",
        "plain",
        'with "double" quotes',
        "with 'single' quotes",
        "back\\slash and 'single'",
        "C:\\Users\\name\\runs",
        "tab\there, newline\nthere, bell\x07, delete\x7f",
        "unicode: caf\u00e9 \u2603 \U0001f680",
        "# not a comment",
        "[not.a.table]",
        'triple """ quote',
        True,
        False,
        0,
        -17,
        2.5,
        1e-05,
        1e22,
        -0.0,
        [],
        ["a", "b # c", 'd"e'],
        {},
        {"venv": "D:\\venvs\\x", "odd key": "v"},
    ],
)
def test_every_value_reads_back_exactly(env, value):
    path = write(env.config / "config.toml", "# top\n[t]\nexisting = 1  # note\n")
    for key in ("fresh", "t.fresh", "t.existing", "new.table.fresh"):
        settings.set_value(path, key, value)
        found = tomllib.loads(path.read_text(encoding="utf-8"))
        for part in key.split("."):
            found = found[part]
        assert found == value and type(found) is type(value)
    assert path.read_text(encoding="utf-8").startswith("# top\n")
    assert "# note" in path.read_text(encoding="utf-8")


def test_keys_that_need_quoting(env):
    path = env.config / "config.toml"
    _tomledit.set_value(path, ("datasets", "my data.v2"), "d")
    _tomledit.set_value(path, ("datasets", "my data.v2"), "e")
    _tomledit.set_value(path, ("datasets", "plain"), "p")
    assert tomllib.loads(path.read_text(encoding="utf-8")) == {
        "datasets": {"my data.v2": "e", "plain": "p"}
    }
    assert _tomledit.unset_value(path, ("datasets", "my data.v2")) is True
    assert tomllib.loads(path.read_text(encoding="utf-8")) == {"datasets": {"plain": "p"}}


def test_unset_value(env):
    path = write(env.project / "tt.toml", ANNOTATED)
    assert settings.unset_value(path, "capture.timing_every") is True
    assert settings.unset_value(path, "capture.timing_every") is False
    assert settings.unset_value(path, "capture.never_there") is False
    assert settings.unset_value(path, "project") is True
    assert settings.unset_value(env.project / "missing.toml", "project") is False
    assert (
        path.read_text(encoding="utf-8")
        == """\
# My settings. Hands off this comment.

[capture]
# why telemetry is off: the fan curve
telemetry = false

# About checkpoints
[checkpoints]
keep_last = 3
"""
    )
    multi = write(
        env.config / "config.toml", '[backends]\npreference = [\n  "a",\n  "b",\n]\nx = 1\n'
    )
    assert settings.unset_value(multi, "backends.preference") is True
    assert multi.read_text(encoding="utf-8") == "[backends]\nx = 1\n"
    with pytest.raises(ValueError, match="by hand"):
        settings.unset_value(multi, "backends")
    assert multi.read_text(encoding="utf-8") == "[backends]\nx = 1\n"


def test_an_edit_is_seen_by_the_next_load(env):
    assert load().get("capture.telemetry") is True
    settings.set_value(env.project / "tt.toml", "capture.telemetry", False)
    assert load().get("capture.telemetry") is False
    settings.unset_value(env.project / "tt.toml", "capture.telemetry")
    assert load().get("capture.telemetry") is True


def test_a_file_with_windows_line_endings_and_a_mark_is_edited_cleanly(env):
    path = env.project / "tt.toml"
    path.write_bytes(b'\xef\xbb\xbf# note\r\nproject = "a"\r\n[capture]\r\ntelemetry = true\r\n')
    settings.set_value(path, "capture.telemetry", False)
    assert path.read_bytes() == b'# note\nproject = "a"\n[capture]\ntelemetry = false\n'


# --- templates ------------------------------------------------------------------------


@pytest.mark.parametrize("kind", ["global", "project", "local"])
def test_templates_are_comments_whose_examples_are_valid(env, kind):
    text = settings.template(kind)
    assert tomllib.loads(text) == {}
    assert all(not line or line.startswith("#") for line in text.split("\n"))
    # Uncommenting every example gives a file the validator accepts in full.
    lines = []
    for line in text.split("\n"):
        body = line[2:] if line.startswith("# ") else ""
        if body.startswith("[") or (
            " = " in body and body.split(" = ")[0].replace("_", "").isalnum()
        ):
            lines.append(body)
    assert len(lines) > 6
    data = tomllib.loads("\n".join(lines))
    clean, problems = settings.validate(data, kind, base=env.project)
    assert problems == [], problems
    assert set(clean) == set(data)
    if kind == "local":
        assert text.startswith("# DO NOT COMMIT THIS FILE")
        assert "store" in data and "datasets" in data
    if kind == "project":
        assert not any(settings.is_machine_key(key) for key in data)
    with pytest.raises(ValueError):
        settings.template("other")


# --- dashboard preferences ------------------------------------------------------------


def test_ui_overrides_replace_one_scope_and_are_checked(env):
    assert settings.read_ui_overrides() == {"version": 1, "global": {}, "projects": {}}
    settings.write_ui_overrides("global", None, {"theme": "dark", "views": {"system": False}})
    settings.write_ui_overrides("project", "demo", {"accent": "#FF0000"})
    assert settings.read_ui_overrides() == {
        "version": 1,
        "global": {"theme": "dark", "views": {"system": False}},
        "projects": {"demo": {"accent": "#ff0000"}},
    }
    # A save replaces what was saved for that scope; it does not add to it.
    stored = settings.write_ui_overrides("global", None, {"density": "compact"})
    assert stored["global"] == {"density": "compact"}
    assert stored["projects"] == {"demo": {"accent": "#ff0000"}}
    settings.write_ui_overrides("project", "demo", None)
    settings.write_ui_overrides("global", None, None)
    assert settings.read_ui_overrides() == {"version": 1, "global": {}, "projects": {}}


@pytest.mark.parametrize(
    "scope, project, values",
    [
        ("global", None, {"theme": "neon"}),
        ("global", None, {"accent": "red"}),
        ("global", None, {"store": "D:/x"}),
        ("global", None, {"views": {"metrics": "no"}}),
        ("global", None, {"charts": {"max_points": 5}}),
        ("global", None, ["theme"]),
        ("project", None, {"theme": "dark"}),
        ("project", "../escape", {"theme": "dark"}),
        ("project", "", {"theme": "dark"}),
        ("everyone", None, {"theme": "dark"}),
    ],
)
def test_an_invalid_save_writes_nothing(env, scope, project, values):
    settings.write_ui_overrides("global", None, {"theme": "light"})
    before = settings.ui_overrides_path().read_bytes()
    with pytest.raises(ValueError):
        settings.write_ui_overrides(scope, project, values)
    assert settings.ui_overrides_path().read_bytes() == before


def test_a_tampered_preferences_file_is_cleaned_on_read(env):
    write(
        settings.ui_overrides_path(),
        json.dumps(
            {
                "global": {"theme": "dark", "accent": "url(x)", "store": "D:/x"},
                "projects": {
                    "ok": {"accent": "#00ff00", "custom_theme": {"text": "expression(1)"}},
                    "../bad": {"accent": "#00ff00"},
                    "empty": {"accent": "nope"},
                    "wrong": "text",
                },
                "extra": {"anything": 1},
            }
        ),
    )
    assert settings.read_ui_overrides() == {
        "version": 1,
        "global": {"theme": "dark"},
        "projects": {"ok": {"accent": "#00ff00"}},
    }
    write(settings.ui_overrides_path(), "not json")
    assert settings.read_ui_overrides() == {"version": 1, "global": {}, "projects": {}}
    write(settings.ui_overrides_path(), "[1, 2]")
    assert settings.read_ui_overrides() == {"version": 1, "global": {}, "projects": {}}


def test_effective_ui_layers_in_order(env):
    store = env.tmp / "store"
    assert settings.effective_ui() == settings.ui_defaults()

    write(
        env.config / "config.toml",
        '[ui]\ntheme = "light"\ndensity = "compact"\n[ui.charts]\nheight = 300\n',
    )
    assert settings.effective_ui()["theme"] == "light"

    settings.write_ui_overrides("global", None, {"theme": "dark"})
    ui = settings.effective_ui()
    assert (ui["theme"], ui["density"], ui["charts"]["height"]) == ("dark", "compact", 300)

    write(
        env.project / "tt.toml",
        'project = "demo"\n[ui]\naccent = "#112233"\ndensity = "comfortable"\n',
    )
    write(env.project / "tt.local.toml", '[ui.colors]\nseries = "mono"\n')
    loaded = load()
    settings.register_project("demo", loaded, store)
    ui = settings.effective_ui("demo", store)
    assert (ui["theme"], ui["density"], ui["accent"]) == ("dark", "comfortable", "#112233")
    assert ui["colors"]["series"] == "mono" and ui["charts"]["height"] == 300
    assert settings.effective_ui(None, store)["accent"] == ""
    assert settings.effective_ui("another", store)["accent"] == ""

    settings.write_ui_overrides("project", "demo", {"accent": "#445566", "theme": "light"})
    ui = settings.effective_ui("demo", store)
    assert (ui["theme"], ui["accent"], ui["colors"]["series"]) == ("light", "#445566", "mono")
    # The project's own settings never leak into the view of no project in particular.
    assert settings.effective_ui(None, store)["theme"] == "dark"


def test_registering_a_project_copies_only_its_appearance(env):
    store = env.tmp / "store"
    write(
        env.project / "tt.toml",
        'project = "demo"\n[capture]\ntelemetry = false\n[ui]\naccent = "#112233"\n',
    )
    write(env.project / "tt.local.toml", 'store = "secret-place"\n[datasets]\nmnist = "private"\n')
    settings.trust_project(env.project)
    loaded = load()
    settings.register_project("demo", loaded, store)
    target = store / "projects" / "demo.json"
    record = json.loads(target.read_text(encoding="utf-8"))
    assert set(record) == {"project", "ui", "updated"}
    assert record["project"] == "demo" and record["ui"] == {"accent": "#112233"}
    assert "secret-place" not in target.read_text(encoding="utf-8")
    assert "private" not in target.read_text(encoding="utf-8")

    stamp = target.stat().st_mtime_ns
    settings.register_project("demo", loaded, store)  # unchanged: not rewritten
    assert target.stat().st_mtime_ns == stamp

    for name in ("../up", "con", "a/b", "", ".hidden", "x" * 65, "C:evil"):
        settings.register_project(name, loaded, store)
        assert settings.registered_project_ui(name, store) == {}
    assert sorted(path.name for path in (store / "projects").iterdir()) == ["demo.json"]

    write(
        target,
        json.dumps({"project": "demo", "ui": {"accent": "javascript:alert(1)", "theme": "dark"}}),
    )
    assert settings.registered_project_ui("demo", store) == {"theme": "dark"}
    write(target, "not json")
    assert settings.registered_project_ui("demo", store) == {}


def test_nothing_is_registered_outside_a_project(env):
    store = env.tmp / "store"
    settings.register_project("demo", load(), store)
    assert not (store / "projects").exists()


def test_the_store_default_is_used_when_registering_without_one(env, monkeypatch):
    monkeypatch.setenv("TT_HOME", str(env.tmp / "home"))
    write(env.project / "tt.toml", '[ui]\ntheme = "dark"\n')
    settings.register_project("demo", load())
    assert settings.registered_project_ui("demo") == {"theme": "dark"}
    assert (env.tmp / "home" / "projects" / "demo.json").is_file()


def test_energy_use_default_validation_and_machine_scope(env):
    assert load().get("energy.use") == "personal"
    assert settings.is_machine_key("energy.use")
    for value in ("personal", "enterprise"):
        assert settings.validate_value("energy.use", value) == (value, None)
    cleaned, problem = settings.validate_value("energy.use", "shared")
    assert cleaned is None and "personal, enterprise" in problem
    write(env.project / "tt.toml", '[energy]\nuse = "enterprise"\n')
    assert load().get("energy.use") == "personal"
    write(env.config / "config.toml", '[energy]\nuse = "enterprise"\n')
    assert load().get("energy.use") == "enterprise"


def test_a_project_file_above_a_directory_with_only_a_local_file_applies(env):
    repo = env.tmp / "repo"
    sub = repo / "exp1"
    sub.mkdir(parents=True)
    (repo / ".git").mkdir()
    write(repo / "tt.toml", 'project = "above"\n[capture]\ntiming_every = 7\n')
    write(sub / "tt.local.toml", 'store = "runs"\n')
    write(env.tmp / "tt.toml", 'project = "planted-above-the-repository"\n')

    loaded = load(cwd=sub)
    assert settings.find_project_file(sub) == repo / "tt.toml"
    assert loaded.get("project") == "above" and loaded.get("capture.timing_every") == 7
    assert [layer.path for layer in loaded.layers[1:]] == [repo / "tt.toml", sub / "tt.local.toml"]
    # What the inherited file names lies beside it, not beside the local file.
    write(repo / "configs" / "default.toml", "lr = 0.1\n")
    write(repo / "tt.toml", 'project = "above"\n[run]\nconfig = "configs/default.toml"\n')
    loaded = load(cwd=sub, refresh=True)
    assert not any("run.config" in w for w in loaded.warnings)
    assert Path(loaded.get("run.config")) == repo / "configs" / "default.toml"
    # One that leads out of the repository is still refused.
    write(env.tmp / "outside.toml", "lr = 0.1\n")
    write(repo / "tt.toml", 'project = "above"\n[run]\nconfig = "../outside.toml"\n')
    loaded = load(cwd=sub, refresh=True)
    assert loaded.get("run.config") == "" and any("run.config" in w for w in loaded.warnings)

    # A nearer one still wins.
    write(sub / "tt.toml", 'project = "nearer"\n')
    assert load(cwd=sub, refresh=True).get("project") == "nearer"


@pytest.mark.parametrize(
    "answer", ["missing", "refuses", "cannot be opened", "untracked", "no repository"]
)
def test_a_local_file_git_cannot_be_asked_about_gets_no_machine_settings(env, monkeypatch, answer):
    from types import SimpleNamespace

    write(env.project / "tt.local.toml", MACHINE)
    settings.trust_project(env.project)
    (env.project / ".git").mkdir()
    answers = {
        "missing": None,
        "refuses": SimpleNamespace(returncode=128, stderr="fatal: detected dubious ownership"),
        "untracked": SimpleNamespace(returncode=1, stderr="error: pathspec did not match"),
        # A worktree whose main directory is away: a repository, and one git cannot read.
        "cannot be opened": SimpleNamespace(
            returncode=128, stderr="fatal: not a git repository: /elsewhere/.git/worktrees/w"
        ),
        "no repository": SimpleNamespace(
            returncode=128,
            stderr="fatal: not a git repository (or any of the parent directories): .git",
        ),
    }
    monkeypatch.setattr(settings, "run_git", lambda *a, **k: answers[answer])
    settings._TRACKED.clear()
    loaded = load(refresh=True)
    if answer in ("missing", "refuses", "cannot be opened"):
        assert_machine_settings_ignored(loaded)
        assert any("git could not be asked" in message for message in loaded.warnings)
        assert settings.git_unchecked(env.project / "tt.local.toml")
        assert not loaded.layers[-1].tracked
    else:
        assert loaded.store() == env.project / "stolen"
        assert not settings.git_unchecked(env.project / "tt.local.toml")
    settings._TRACKED.clear()


@pytest.mark.skipif(shutil.which("git") is None, reason="needs git")
def test_git_is_asked_about_a_file_whose_directory_is_not_there_yet(tmp_path, monkeypatch):
    """`tt project new` asks before it makes the project, and git starts in no missing directory."""

    def git(*arguments):
        subprocess.run(["git", *arguments], cwd=tmp_path, check=True, capture_output=True)

    git("init", "-q")
    settings._TRACKED.clear()
    assert settings._git_state(tmp_path / "new" / "tt.local.toml") is False
    assert settings._git_state(tmp_path / "deep" / "er" / "tt.local.toml") is False
    # A committed file whose directory was since deleted is still a committed file.
    (tmp_path / "old").mkdir()
    (tmp_path / "old" / "tt.local.toml").write_text("", encoding="utf-8")
    git("add", "-f", "old/tt.local.toml")
    shutil.rmtree(tmp_path / "old")
    assert settings._git_state(tmp_path / "old" / "tt.local.toml") is True
    # The path is taken letter for letter: a name with a pattern in it matches only itself.
    assert settings._git_state(tmp_path / "o*" / "tt.local.toml") is False
    # Letter case counts where the disk tells it apart, and not where it does not.
    monkeypatch.setattr(settings, "_CASE_BLIND", False)
    assert settings._git_state(tmp_path / "OLD" / "tt.local.toml") is False
    settings._TRACKED.clear()
    monkeypatch.setattr(settings, "_CASE_BLIND", True)
    assert settings._git_state(tmp_path / "OLD" / "tt.local.toml") is True
    assert settings._git_state(tmp_path / "O*" / "tt.local.toml") is False
    settings._TRACKED.clear()


def test_outside_a_repository_git_is_not_asked(env, monkeypatch):
    def asked(*args, **kwargs):
        raise AssertionError("git was asked outside a repository")

    write(env.project / "tt.local.toml", MACHINE)
    settings.trust_project(env.project)
    monkeypatch.setattr(settings, "run_git", asked)
    settings._TRACKED.clear()
    assert load(refresh=True).store() == env.project / "stolen"


def test_a_project_reached_through_a_link_is_asked_about_in_its_real_repository(
    tmp_path, monkeypatch
):
    import os
    from types import SimpleNamespace

    repository = tmp_path / "repository"
    project = repository / "project"
    project.mkdir(parents=True)
    (repository / ".git").mkdir()
    alias = tmp_path / "elsewhere" / "alias"
    alias.parent.mkdir()
    try:
        os.symlink(project, alias, target_is_directory=True)
    except OSError:
        _winapi = pytest.importorskip("_winapi")
        _winapi.CreateJunction(str(project), str(alias))
    asked = []

    def run_git(args, cwd, timeout=20.0):
        asked.append((Path(cwd), args[-1]))
        return SimpleNamespace(returncode=0, stderr="")

    monkeypatch.setattr(settings, "run_git", run_git)
    settings._TRACKED.clear()
    # No directory above the link holds a repository; the one it leads to does.
    assert settings._git_state(alias / "tt.local.toml") is True
    assert asked and os.path.samefile(asked[0][0], project)
    assert asked[0][1].endswith(")tt.local.toml")
    settings._TRACKED.clear()
