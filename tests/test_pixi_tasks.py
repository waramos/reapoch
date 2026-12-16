"""Every test file that needs PyTorch is in the task CI runs PyTorch's tests with.

The main suite has no PyTorch and skips such a file, so one left out of `test-torch` runs
nowhere.
"""

from __future__ import annotations

import ast
import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def _skips_without_torch(path: Path) -> bool:
    for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
        if (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Attribute)
            and node.func.attr == "importorskip"
            and node.args
            and isinstance(node.args[0], ast.Constant)
            and node.args[0].value == "torch"
        ):
            return True
    return False


def test_every_test_file_that_skips_without_torch_is_in_test_torch():
    pixi = tomllib.loads((ROOT / "pixi.toml").read_text(encoding="utf-8"))
    listed = set(pixi["feature"]["torch"]["tasks"]["test-torch"]["cmd"].split()[1:])
    gated = {
        f"tests/{path.name}"
        for path in (ROOT / "tests").glob("test_*.py")
        if _skips_without_torch(path)
    }
    missing = " ".join(sorted(gated - listed))
    assert not missing, f"add to test-torch in pixi.toml: {missing}"
