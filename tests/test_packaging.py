"""Package metadata, single-source version, wheel config, and PyPI description."""

from __future__ import annotations

import ast
import importlib.metadata
import re
import tomllib
from pathlib import Path

import pytest

from training_tracker import __version__
from training_tracker.launcher import cli

ROOT = Path(__file__).resolve().parents[1]


def _pyproject() -> dict:
    with (ROOT / "pyproject.toml").open("rb") as stream:
        return tomllib.load(stream)


def _ast_version(path: Path) -> str:
    tree = ast.parse(path.read_text(encoding="utf-8"))
    for node in tree.body:
        if isinstance(node, ast.Assign):
            for target in node.targets:
                if isinstance(target, ast.Name) and target.id == "__version__":
                    value = node.value
                    if isinstance(value, ast.Constant) and isinstance(value.value, str):
                        return value.value
    raise AssertionError(f"__version__ literal not found in {path}")


def test_distribution_name_and_console_script():
    project = _pyproject()["project"]
    assert project["name"] == "reapoch"
    assert project["scripts"]["tt"] == "training_tracker.launcher.cli:main"


def test_doctor_distribution_name(monkeypatch, capsys):
    from training_tracker import probes
    from training_tracker.probes import hardware

    monkeypatch.setattr(hardware, "system_info", lambda **kwargs: {})
    monkeypatch.setattr(probes, "default_probes", lambda: [])
    monkeypatch.setattr(probes, "sample_once", lambda *args: {})
    monkeypatch.setattr(cli.envspec, "configured_backends", lambda: {})
    monkeypatch.setattr(cli.time, "sleep", lambda seconds: None)

    assert cli.main(["doctor"]) == 0
    assert capsys.readouterr().out.splitlines()[0] == f"reapoch {__version__}"


def test_version_has_one_source_and_matches_cli_and_metadata(capsys):
    data = _pyproject()
    project = data["project"]
    assert "version" not in project
    assert "version" in project.get("dynamic", [])
    version_path = data["tool"]["hatch"]["version"]["path"]
    assert version_path == "src/training_tracker/__init__.py"
    assert _ast_version(ROOT / version_path) == __version__

    with pytest.raises(SystemExit) as stopped:
        cli.main(["--version"])
    assert stopped.value.code == 0
    assert capsys.readouterr().out.strip() == f"tt {__version__}"

    try:
        dist_version = importlib.metadata.version("reapoch")
    except importlib.metadata.PackageNotFoundError:
        dist_version = None
    if dist_version is not None:
        assert dist_version == __version__


def test_wheel_and_sdist_include_skills_and_docs():
    hatch_build = _pyproject()["tool"]["hatch"]["build"]["targets"]
    assert hatch_build["wheel"]["force-include"]["skills"] == "training_tracker/skills"
    sdist_include = set(hatch_build["sdist"]["include"])
    assert {"/skills", "/docs"} <= sdist_include


def test_pypi_readme_uses_absolute_urls():
    readme_rel = _pyproject()["project"]["readme"]
    assert readme_rel == "docs/pypi.md"
    content = (ROOT / readme_rel).read_text(encoding="utf-8")
    assert "<picture" not in content
    srcs = re.findall(r'src="([^"]+)"', content)
    assert srcs and all(url.startswith("https://") for url in srcs)
    links = re.findall(r"\[[^\]]+\]\(([^)]+)\)", content)
    assert links and all(url.startswith("https://") for url in links)
