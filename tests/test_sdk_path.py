"""What the launcher puts on a training process's module search path."""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

from training_tracker.launcher import supervisor


def _wheel_layout(root: Path) -> Path:
    """A directory shaped like the site-packages of a wheel install, with a neighbour package."""
    site = root / "env" / "Lib" / "site-packages"
    package = site / "training_tracker"
    package.mkdir(parents=True)
    (package / "__init__.py").write_text("MARK = 'sdk'\n", encoding="utf-8")
    (site / "reapoch-0.1.0.dist-info").mkdir()
    decoy = site / "decoy"
    decoy.mkdir()
    (decoy / "__init__.py").write_text("MARK = 'launcher'\n", encoding="utf-8")
    return package


def _imports(search_path: str, module: str) -> subprocess.CompletedProcess:
    env = {**os.environ, "PYTHONPATH": search_path}
    return subprocess.run(
        [
            sys.executable,
            "-I",
            "-c",
            f"import sys; sys.path.insert(0, {search_path!r}); import {module}",
        ],
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )


def test_a_source_tree_is_put_on_the_path_as_it_is(tmp_path):
    package = tmp_path / "src" / "training_tracker"
    package.mkdir(parents=True)
    (package / "__init__.py").write_text("", encoding="utf-8")
    assert supervisor._sdk_path(package, tmp_path / "home") == str(tmp_path / "src")


def test_a_wheel_install_shares_only_the_tracker_with_the_child(tmp_path):
    package = _wheel_layout(tmp_path)
    home = tmp_path / "home"

    shared = supervisor._sdk_path(package, home)

    # The launcher's site-packages holds its own torch, numpy and the rest. Handing that whole
    # directory to a training environment lets them shadow the environment's own packages.
    assert Path(shared) != package.parent
    assert sorted(p.name for p in Path(shared).iterdir()) == ["training_tracker"]
    assert _imports(shared, "training_tracker").returncode == 0
    assert _imports(shared, "decoy").returncode != 0
    # A second launch finds the same directory and does not build another.
    assert supervisor._sdk_path(package, home) == shared


def test_a_launch_that_loses_the_race_for_the_shared_directory_cleans_up(tmp_path, monkeypatch):
    package = _wheel_layout(tmp_path)
    home = tmp_path / "home"
    real_rename = os.rename
    lost = []

    def another_launch_won(source, target):
        lost.append(target)
        # The other launch's directory is in place by the time this one tries to move its own.
        winner = Path(target)
        (winner / package.name).mkdir(parents=True)
        (winner / package.name / "__init__.py").write_text("MARK = 'sdk'\n", encoding="utf-8")
        monkeypatch.setattr(supervisor.os, "rename", real_rename)
        raise FileExistsError(target)

    monkeypatch.setattr(supervisor.os, "rename", another_launch_won)
    shared = Path(supervisor._sdk_path(package, home))
    # Without this the test would pass on code that never moves a directory into place.
    assert len(lost) == 1
    assert (shared / package.name / "__init__.py").is_file()
    # Nothing of the losing attempt is left beside it, and the installed package is whole.
    assert [p.name for p in shared.parent.iterdir()] == [shared.name]
    assert (package / "__init__.py").read_text(encoding="utf-8") == "MARK = 'sdk'\n"


def test_powershell_is_named_by_its_full_path(monkeypatch):
    from training_tracker import _util

    monkeypatch.setenv("SystemRoot", r"X:\Invented")
    path = _util.windows_powershell()
    assert path.startswith(r"X:\Invented") and path.endswith("powershell.exe")
    assert os.path.dirname(path), "a bare name would be looked for in the working directory"


def test_a_wheel_put_back_at_the_same_path_is_not_read_from_the_older_copy(tmp_path):
    package = _wheel_layout(tmp_path)
    home = tmp_path / "home"
    first = supervisor._sdk_path(package, home)
    # Installed again with the same version: only the file's time says it is another copy.
    init = package / "__init__.py"
    stamp = init.stat().st_mtime_ns + 5 * 10**9
    os.utime(init, ns=(stamp, stamp))
    second = supervisor._sdk_path(package, home)
    assert second != first and (Path(second) / package.name / "__init__.py").is_file()
    assert supervisor._sdk_path(package, home) == second
