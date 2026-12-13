"""Shared fixtures. Every test gets its own empty store."""

from __future__ import annotations

import os
import platform
import shutil
from pathlib import Path

import pytest

import training_tracker.sdk.run as run_module
from training_tracker import settings
from training_tracker._util import atomic_write_json, now
from training_tracker.probes.hardware import hardware_fingerprint

INVENTED_CPU = "Invented CPU (tests)"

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
def isolated_settings(tmp_path_factory):
    """Keep every test and its child processes away from real user settings.

    With patches of its own: a test that calls `monkeypatch.undo()` to take back what it
    patched must not take this back with it.

    Where pytest keeps its temporary files may itself lie inside a repository (a
    `--basetemp` in a checkout, a `TMPDIR` in one). The projects the tests make are in
    none, so a `.git` is seen only where a test put it: below those temporary files.
    """
    directory = tmp_path_factory.mktemp("settings")
    base = tmp_path_factory.getbasetemp()
    bases = {Path(base), Path(os.path.realpath(base))}
    exists = settings._exists

    def exists_here(path):
        return exists(path) and (path.name != ".git" or not bases.isdisjoint(path.parents))

    with pytest.MonkeyPatch.context() as patch:
        patch.setenv("TT_CONFIG_DIR", str(directory))
        patch.setenv("TT_PROJECT_DIR", "")
        patch.setattr(settings, "_exists", exists_here)
        settings._forget()
        yield
    settings._forget()


@pytest.fixture(scope="session")
def hardware_cache(tmp_path_factory):
    """An invented machine, described once per session.

    The description is cached per store, and every test has its own store. With this
    copied into each, no test and no training script a test launches asks the real
    machine what it is: the tests read no hardware, and they save the second or two
    that asking costs on Windows.
    """
    info = {
        "os": f"{platform.system()} (invented)",
        "os_family": platform.system(),
        "machine": "x86_64",
        "cpu": INVENTED_CPU,
        "cpu_cores": 4,
        "cpu_threads": 8,
        "ram_gb": 16,
    }
    info["fingerprint"] = hardware_fingerprint(info)
    path = tmp_path_factory.mktemp("hardware") / "cache" / "hardware.json"
    path.parent.mkdir(parents=True)
    atomic_write_json(path, {**info, "_cached_at": now()})
    return path


@pytest.fixture
def store(tmp_path, hardware_cache):
    """Point the tracker at a temporary store and clear launcher variables."""
    home = tmp_path / "home"
    # Patches of its own, as for the settings: they outlast a test's `monkeypatch.undo()`.
    with pytest.MonkeyPatch.context() as patch:
        patch.setenv("TT_HOME", str(home))
        for var in _TT_VARS:
            patch.delenv(var, raising=False)
        if hardware_cache.is_file():
            (home / "cache").mkdir(parents=True)
            shutil.copy(hardware_cache, home / "cache" / "hardware.json")
        yield home
        # The SDK keeps one active run per process; do not leak it into the next test.
        active = run_module.active_run()
        if active is not None:
            active.finish()
