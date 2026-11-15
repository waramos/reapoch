"""The distribution can change names without changing the import or command."""

import tomllib
from pathlib import Path

from training_tracker import __version__
from training_tracker.launcher import cli


def test_distribution_name_and_console_script():
    path = Path(__file__).resolve().parents[1] / "pyproject.toml"
    with path.open("rb") as stream:
        project = tomllib.load(stream)["project"]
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
