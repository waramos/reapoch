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
