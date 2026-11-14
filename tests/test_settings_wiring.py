"""Settings used by the SDK and launcher, including capture boundaries."""

from pathlib import Path

from training_tracker import settings
from training_tracker.launcher import envspec
from training_tracker.paths import ensure_store, load_machine_config, tt_home
from training_tracker.sdk.datasets import resolve_alias


def test_store_uses_settings_and_environment_fast_path(monkeypatch, tmp_path):
    monkeypatch.delenv("TT_HOME", raising=False)
    settings.global_config_path().write_text('store = "runs-here"\n', encoding="utf-8")
    assert tt_home() == settings.config_dir() / "runs-here"
    monkeypatch.setenv("TT_HOME", str(tmp_path / "explicit"))
    monkeypatch.setattr(settings, "load", lambda: (_ for _ in ()).throw(AssertionError()))
    assert tt_home() == tmp_path / "explicit"


def test_machine_paths_resolve_from_settings_file_and_ignore_legacy(store):
    (store / "config.toml").write_text('[datasets]\nlegacy = "ignored"\n', encoding="utf-8")
    settings.global_config_path().write_text(
        '[datasets]\ntoy = "data"\n[backends.environments]\ncpu = {python = "python"}\n',
        encoding="utf-8",
    )
    assert "legacy" not in load_machine_config()["datasets"]
    assert resolve_alias("toy") == settings.config_dir() / "data"
    assert Path(envspec.for_backend("cpu").path) == settings.config_dir() / "python"
    assert envspec.configured_backends()["cpu"] == envspec.for_backend("cpu")


def test_store_protects_itself_from_git(tmp_path):
    root = ensure_store(tmp_path / ".tt")
    assert (root / ".gitignore").read_text(encoding="utf-8") == "*\n"
    assert ensure_store(root) == root


def test_missing_alias_explains_settings_command():
    import pytest

    with pytest.raises(KeyError, match="tt config set datasets.NAME PATH"):
        resolve_alias("missing")
