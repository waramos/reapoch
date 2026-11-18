"""`tt agent path` and `tt agent install`: packaged skills and safe copying."""

from __future__ import annotations

from pathlib import Path

import pytest

from training_tracker import __version__
from training_tracker.launcher import agent_cli
from training_tracker.launcher.cli import _tilde, main

ROOT = Path(__file__).resolve().parents[1]


def test_agent_path_prints_existing_skills_dir(capsys):
    assert main(["agent", "path"]) == 0
    printed = Path(capsys.readouterr().out.strip())
    assert printed == (ROOT / "skills").resolve()
    assert (printed / "reapoch-read" / "SKILL.md").is_file()
    assert (printed / "reapoch-read" / "reference" / "segmentation.md").is_file()
    assert (printed / "reapoch-run" / "SKILL.md").is_file()


def test_skills_dir_prefers_packaged_location_when_present(tmp_path, monkeypatch):
    pkg = tmp_path / "site-packages" / "training_tracker"
    (pkg / "launcher").mkdir(parents=True)
    fake_module = pkg / "launcher" / "agent_cli.py"
    fake_module.write_text("", encoding="utf-8")
    packaged_skills = pkg / "skills"
    (packaged_skills / "reapoch-read").mkdir(parents=True)
    monkeypatch.setattr(agent_cli, "__file__", str(fake_module))
    assert agent_cli.skills_dir() == packaged_skills.resolve()


def test_agent_install_dry_run_writes_nothing(tmp_path, capsys):
    dest = tmp_path / "agent-skills"
    assert main(["agent", "install", "--to", str(dest), "--dry-run"]) == 0
    out = capsys.readouterr().out
    assert not dest.exists()
    assert f"would write {_tilde(dest / 'reapoch-read' / 'SKILL.md')}" in out
    assert f"would write {_tilde(dest / 'reapoch-run' / 'SKILL.md')}" in out
    assert "AGENTS.md" in out


def test_agent_install_copies_stamps_version_and_is_idempotent(tmp_path, capsys):
    dest = tmp_path / "agent-skills"
    agents_md = tmp_path / "AGENTS.md"
    agents_md.write_text("# Existing instructions\n", encoding="utf-8")

    assert main(["agent", "install", "--to", str(dest)]) == 0
    out = capsys.readouterr().out
    assert f"wrote {_tilde(dest / 'reapoch-read' / 'SKILL.md')}" in out
    assert f"wrote {_tilde(dest / 'reapoch-read' / 'reference' / 'segmentation.md')}" in out
    assert f"wrote {_tilde(dest / 'reapoch-run' / 'SKILL.md')}" in out
    assert "Optional lines to paste into your AGENTS.md:" in out
    # Never touches AGENTS.md.
    assert agents_md.read_text(encoding="utf-8") == "# Existing instructions\n"

    for skill_name in ("reapoch-read", "reapoch-run"):
        src_text = (ROOT / "skills" / skill_name / "SKILL.md").read_text(encoding="utf-8")
        installed_text = (dest / skill_name / "SKILL.md").read_text(encoding="utf-8")
        assert installed_text.startswith("---\n")
        assert installed_text.startswith(src_text.rstrip("\r\n"))
        assert installed_text.endswith(f"\n<!-- reapoch-version: {__version__} -->\n")

    assert (dest / "reapoch-read" / "reference" / "segmentation.md").read_bytes() == (
        ROOT / "skills" / "reapoch-read" / "reference" / "segmentation.md"
    ).read_bytes()

    # Re-running without changes reports unchanged and succeeds.
    assert main(["agent", "install", "--to", str(dest)]) == 0
    repeat_out = capsys.readouterr().out
    assert f"unchanged {_tilde(dest / 'reapoch-read' / 'SKILL.md')}" in repeat_out
    assert "wrote " not in repeat_out


def test_agent_install_refuses_differing_file_without_force_and_writes_nothing(tmp_path, capsys):
    dest = tmp_path / "agent-skills"
    assert main(["agent", "install", "--to", str(dest)]) == 0
    capsys.readouterr()

    edited = dest / "reapoch-read" / "SKILL.md"
    edited.write_text("local edits\n", encoding="utf-8")
    # Remove the other skill so we verify pre-flight stops before writing anything.
    other = dest / "reapoch-run" / "SKILL.md"
    other.unlink()

    with pytest.raises(SystemExit) as stopped:
        main(["agent", "install", "--to", str(dest)])
    assert "--force" in str(stopped.value)
    assert edited.read_text(encoding="utf-8") == "local edits\n"
    assert not other.exists()

    assert main(["agent", "install", "--to", str(dest), "--force"]) == 0
    out = capsys.readouterr().out
    assert f"overwrote {_tilde(edited)}" in out
    assert f"wrote {_tilde(other)}" in out
    assert f"<!-- reapoch-version: {__version__} -->" in edited.read_text(encoding="utf-8")


def test_agent_install_requires_to_and_rejects_file_target(tmp_path):
    with pytest.raises(SystemExit) as missing_to:
        main(["agent", "install"])
    assert missing_to.value.code == 2

    target_file = tmp_path / "not-a-dir"
    target_file.write_text("x", encoding="utf-8")
    with pytest.raises(SystemExit) as bad_target:
        main(["agent", "install", "--to", str(target_file)])
    assert "not a directory" in str(bad_target.value)
