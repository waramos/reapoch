"""The SDK must import with nothing but the standard library.

Training scripts import it inside environments we do not control (a pinned
DirectML environment, a ROCm nightly venv, Kaggle), so a third-party import
anywhere on this path would break them.
"""

from __future__ import annotations

import ast
import subprocess
import sys
from pathlib import Path

import pytest

PACKAGE = Path(__file__).resolve().parents[1] / "src" / "training_tracker"
# Subpackages a training script or the launcher may import. `envs` creates
# environments for the launcher and is used by `tt env`, so it is held to the same.
STDLIB_ONLY = (
    "_util.py",
    "paths.py",
    "demo.py",
    "__init__.py",
    "store",
    "sdk",
    "probes",
    "launcher",
    "envs",
)
# `launcher/cli.py` reaches the server and report modules lazily, inside functions.
ALLOWED_OPTIONAL = {"psutil", "pynvml"}


def _top_level_imports(path: Path) -> set[str]:
    """Modules imported at module load, ignoring imports inside functions."""
    tree = ast.parse(path.read_text(encoding="utf-8"))
    names: set[str] = set()
    for node in tree.body:
        if isinstance(node, ast.Import):
            names.update(alias.name.split(".")[0] for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
            names.add(node.module.split(".")[0])
    return names


def _files() -> list[Path]:
    files: list[Path] = []
    for entry in STDLIB_ONLY:
        target = PACKAGE / entry
        files += sorted(target.rglob("*.py")) if target.is_dir() else [target]
    return files


@pytest.mark.parametrize("path", _files(), ids=lambda p: str(p.relative_to(PACKAGE)))
def test_no_third_party_imports_at_module_load(path):
    third_party = {
        name
        for name in _top_level_imports(path)
        if name not in sys.stdlib_module_names and name != "training_tracker"
    }
    assert third_party <= ALLOWED_OPTIONAL, f"{path.name} imports {sorted(third_party)}"


def test_sdk_imports_in_an_isolated_interpreter():
    """Import with site-packages disabled, so only the standard library is available."""
    code = (
        "import sys; sys.path.insert(0, sys.argv[1]); "
        "import training_tracker as tt, training_tracker.launcher.cli, training_tracker.probes; "
        "bad = sorted(m for m in sys.modules if m.split('.')[0] in "
        "('torch', 'numpy', 'fastapi', 'uvicorn', 'pydantic')); "
        "assert not bad, bad; print(tt.__version__)"
    )
    result = subprocess.run(
        [sys.executable, "-I", "-S", "-c", code, str(PACKAGE.parent)],
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip()
