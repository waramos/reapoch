"""Project instructions are shared, optional and never replace local instructions."""

from __future__ import annotations

import argparse
import re
import shlex
from pathlib import Path

import pytest

from training_tracker import envs
from training_tracker.launcher import agent_cli, cli, env_cli


@pytest.fixture
def machine(tmp_path, monkeypatch):
    machine = envs.Machine(
        platform="linux", tools={}, store=tmp_path / "store", config_dir=tmp_path / "config"
    )
    monkeypatch.setattr(envs, "this_machine", lambda: machine)
    return machine


def test_project_writes_template(tmp_path, machine):
    project = tmp_path / "project"
    assert cli.main(["project", "new", str(project)]) == 0
    assert (project / "AGENTS.md").read_text(encoding="utf-8") == agent_cli.PROJECT_TEMPLATE
    assert b"\r" not in (project / "AGENTS.md").read_bytes()


@pytest.mark.parametrize("existing", ["file", "directory", "symlink"])
def test_project_preserves_agents_md(tmp_path, machine, existing):
    project = tmp_path / "project"
    project.mkdir()
    path = project / "AGENTS.md"
    if existing == "directory":
        path.mkdir()
    elif existing == "symlink":
        target = tmp_path / "instructions"
        target.write_text("local instructions\n", encoding="utf-8")
        try:
            path.symlink_to(target)
        except OSError:
            pytest.skip("symlinks are unavailable")
    else:
        path.write_text("local instructions\n", encoding="utf-8")
    assert cli.main(["project", "new", str(project)]) == 0
    if existing == "directory":
        assert path.is_dir()
    else:
        assert path.read_text(encoding="utf-8") == "local instructions\n"


@pytest.mark.parametrize("dry_run", [False, True])
def test_project_can_omit_template(tmp_path, machine, capsys, dry_run):
    project = tmp_path / "project"
    args = ["project", "new", str(project), "--no-agents-md"]
    assert cli.main([*args, *(["--dry-run"] if dry_run else [])]) == 0
    assert not (project / "AGENTS.md").exists()
    assert "AGENTS.md" not in capsys.readouterr().out


def test_project_dry_run_lists_template_without_writing(tmp_path, machine, capsys):
    project = tmp_path / "project"
    assert cli.main(["project", "new", str(project), "--dry-run"]) == 0
    assert "AGENTS.md" in capsys.readouterr().out
    assert not project.exists()


@pytest.mark.parametrize("omit", [False, True])
def test_project_with_environment_asks_for_the_file_in_the_request(tmp_path, monkeypatch, omit):
    """With --tool the project is planned with its environment: the request carries the choice."""
    project = tmp_path / "project"
    seen = {}

    def create(data, dry_run, command, *, yes):
        seen.update(data["project"])
        return 0

    monkeypatch.setattr(env_cli, "create", create)
    args = ["project", "new", str(project), "--tool", "uv"]
    if omit:
        args.append("--no-agents-md")
    assert cli.main(args) == 0
    assert seen["agents_md"] is (not omit)


def test_the_plan_writes_the_file_unless_it_is_left_out_or_there_already(tmp_path):
    """One plan for the command, its dry run and the dashboard: the file is a step in it."""
    from training_tracker import envs
    from training_tracker.envs import scaffold

    machine = envs.this_machine()
    for agents_md, existing, expected in (
        (True, False, True),
        (False, False, False),
        (True, True, False),
    ):
        directory = tmp_path / f"p-{agents_md}-{existing}"
        if existing:
            directory.mkdir()
            (directory / "AGENTS.md").write_text("mine\n", encoding="utf-8")
        project, problems, _ = envs.validate_project(
            str(directory), None, False, machine, agents_md=agents_md
        )
        assert problems == []
        written = [Path(step.path).name for step in envs.project_steps(project, machine.platform)]
        assert (scaffold.AGENTS_FILE in written) is expected


def test_refused_environment_writes_nothing(tmp_path, monkeypatch):
    monkeypatch.setattr(env_cli, "create", lambda *args, **kw: 8)
    project = tmp_path / "project"
    assert cli.main(["project", "new", str(project), "--tool", "uv"]) == 8
    assert not project.exists()


def test_template_prints_only_to_stdout(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("TT_AGENT", "1")
    before = set(tmp_path.rglob("*"))
    assert cli.main(["agent", "template"]) == 0
    captured = capsys.readouterr()
    assert captured.out == agent_cli.PROJECT_TEMPLATE
    assert captured.err == ""
    assert set(tmp_path.rglob("*")) == before


def test_template_shape_and_placeholders():
    lines = agent_cli.PROJECT_TEMPLATE.splitlines()
    assert len(lines) < 70
    assert max(map(len, lines)) <= 100
    placeholders = [line for line in lines if "TODO" in line]
    assert len(placeholders) == 12
    assert all(line.startswith("| ") and line.endswith(" |") for line in placeholders)


def test_template_commands_and_flags_exist():
    commands = re.findall(r"`(tt [^`]+)`", agent_cli.PROJECT_TEMPLATE)
    assert len(commands) == 17
    for command in commands:
        parser = cli.build_parser()
        for token in shlex.split(command)[1:]:
            actions = [a for a in parser._actions if isinstance(a, argparse._SubParsersAction)]
            if actions:
                assert token in actions[0].choices, command
                parser = actions[0].choices[token]
            elif token.startswith("-"):
                assert token in parser._option_string_actions, command


def test_install_mentions_full_template(tmp_path, capsys):
    assert cli.main(["agent", "install", "--to", str(tmp_path / "skills")]) == 0
    assert "tt agent template" in capsys.readouterr().out
