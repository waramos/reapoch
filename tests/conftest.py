"""Shared fixtures. Every test gets its own empty store."""

from __future__ import annotations

import os
import shutil

import pytest

import training_tracker.sdk.run as run_module
from training_tracker import settings
from training_tracker.probes.hardware import system_info

_TT_VARS = (
    "TT_RUN_DIR",
    "TT_RESUME",
    "TT_RESUME_FROM",
    "TT_SUPERVISED",
    "TT_BACKEND",
    "TT_STRICT_DEVICE",
    "TT_EPOCH_BUDGET",
)


@pytest.fixture(autouse=True)
def isolated_settings(monkeypatch, tmp_path_factory):
    """Keep every test and its child processes away from real user settings."""
    directory = tmp_path_factory.mktemp("settings")
    monkeypatch.setenv("TT_CONFIG_DIR", str(directory))
    monkeypatch.setenv("TT_PROJECT_DIR", "")
    settings._forget()
    yield
    settings._forget()


@pytest.fixture(scope="session")
def hardware_cache(tmp_path_factory):
    """Describe the machine once per session.

    The description costs a second or two on Windows and is cached per store.
    Every test has its own store, so without this each test, and each training
    script a test launches, would pay that cost again.
    """
    home = tmp_path_factory.mktemp("hardware")
    previous = os.environ.get("TT_HOME")
    os.environ["TT_HOME"] = str(home)
    try:
        system_info()
    finally:
        if previous is None:
            os.environ.pop("TT_HOME", None)
        else:
            os.environ["TT_HOME"] = previous
    return home / "cache" / "hardware.json"


@pytest.fixture
def store(monkeypatch, tmp_path, hardware_cache):
    """Point the tracker at a temporary store and clear launcher variables."""
    home = tmp_path / "home"
    monkeypatch.setenv("TT_HOME", str(home))
    for var in _TT_VARS:
        monkeypatch.delenv(var, raising=False)
    if hardware_cache.is_file():
        (home / "cache").mkdir(parents=True)
        shutil.copy(hardware_cache, home / "cache" / "hardware.json")
    yield home
    # The SDK keeps one active run per process; do not leak it into the next test.
    active = run_module.active_run()
    if active is not None:
        active.finish()
