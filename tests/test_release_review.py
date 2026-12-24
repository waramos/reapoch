"""What the last review before 0.1.0 found, each with the test that fails without its fix.

Three independent reviews read the release candidate. These are the defects that held up: a
device check that asked the wrong PyTorch, two ways a run or a project from someone else
could have git start a program, text from a run that could drive the terminal, and a step
that was another session's or was printed as a count.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import textwrap
import time
import zipfile
from pathlib import Path
from types import SimpleNamespace

import pytest

import training_tracker as tt
from training_tracker import _util
from training_tracker._util import atomic_write_json
from training_tracker.launcher import cli, supervisor
from training_tracker.launcher.supervisor import LaunchRequest, launch
from training_tracker.probes import provenance
from training_tracker.remote import agent
from training_tracker.remote.pull import pull_once
from training_tracker.remote.transport import parse_url
from training_tracker.report.page import build_html
from training_tracker.report.text import build_log_entry, build_markdown
from training_tracker.store import RunPaths, RunReader, bundle, lineage
from training_tracker.store.bundle import export_run, import_run
from training_tracker.store.compare import compare
from training_tracker.store.summary import summarize

GIT = shutil.which("git")
REPO_ROOT = Path(__file__).parents[1]
needs_git = pytest.mark.skipif(GIT is None, reason="needs git")


def _git(cwd, *args):
    names = ["-c", "user.name=t", "-c", "user.email=t@example.invalid", "-c", "core.autocrlf=false"]
    return subprocess.run(
        [GIT, *names, *args], cwd=cwd, capture_output=True, text=True, timeout=60, check=False
    )


def _by_hand(store, name, status, steps=()):
    paths = RunPaths(store / "runs" / name)
    paths.ensure()
    atomic_write_json(
        paths.run_json,
        {"schema_version": 1, "id": name, "name": name, "project": "demo", "created": 1},
    )
    atomic_write_json(paths.status_json, status)
    paths.scalars.parent.mkdir(exist_ok=True)
    paths.scalars.write_text(
        "".join(json.dumps({"step": s, "t": 1.0 + s, "m": {"loss": 1.0}}) + "\n" for s in steps),
        encoding="utf-8",
    )
    return RunReader(paths.root)


# --- the device check asks the training environment's PyTorch ------------------------------------


def test_the_device_check_does_not_import_from_the_launchers_site_packages(tmp_path):
    """An installed wheel, and a training process that reaches it through the launcher's link."""
    site = tmp_path / "env" / "Lib" / "site-packages"
    package = site / "training_tracker"
    skip = shutil.ignore_patterns("__pycache__", "static")
    shutil.copytree(Path(tt.__file__).parent, package, ignore=skip)
    (site / "reapoch-0.1.0.dist-info").mkdir()
    # The launcher's own PyTorch. The training environment has another, or as here none.
    (site / "torch").mkdir()
    (site / "torch" / "__init__.py").write_text("LAUNCHERS = True\n", encoding="utf-8")
    shared = supervisor._sdk_path(package, tmp_path / "home")

    script = textwrap.dedent(
        """
        import json, os, subprocess, sys
        from training_tracker.torch import capabilities
        seen = {}
        def run(command, **kwargs):
            seen["path"] = kwargs["env"]["PYTHONPATH"].split(os.pathsep)[0]
            return subprocess.CompletedProcess(command, 0, "{}", "")
        capabilities.subprocess.run = run
        capabilities._run_child("cpu", None)
        print(json.dumps(seen["path"]))
        """
    )
    # `training_tracker.torch` imports torch as it loads; what matters is what its child gets.
    stand_in = tmp_path / "training-env"
    (stand_in / "torch").mkdir(parents=True)
    (stand_in / "torch" / "__init__.py").write_text(
        "def __getattr__(name):\n    raise AttributeError(name)\n", encoding="utf-8"
    )
    result = subprocess.run(
        [sys.executable, "-c", script],
        env={**os.environ, "PYTHONPATH": os.pathsep.join([shared, str(stand_in)])},
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )
    assert result.returncode == 0, result.stderr
    first = Path(json.loads(result.stdout.splitlines()[-1]))
    assert first == Path(shared)
    assert not (first / "torch").exists(), "the child would import the launcher's torch"


# --- git starts no program for a command that only reads -----------------------------------------


@pytest.mark.parametrize(
    ("parts", "unsafe"),
    [
        (("HEAD",), True),
        (("artifacts", "model", "head"), True),
        (("artifacts", "Head"), True),
        (("artifacts", "head", "weights.bin"), False),
        (("artifacts", "head.json"), False),
        (("artifacts", "config"), False),
        # An older Mac disk drops these characters from a name, and git is asked for `HEAD`.
        (("H\u200cEAD",), True),
        ((".\ufeffgit", "config"), True),
        (("artifacts", "\x9b2J.txt"), True),
        (("artifacts", "com1.txt"), True),
        (("artifacts", "lpt\u00b9 .log"), True),
        (("artifacts", "com10.txt"), False),
        (("artifacts", "ends."), True),
        (("artifacts", "a:b"), True),
        (("artifacts", "gr\u00fc\u00df \u4e2d.txt"), False),
        (("launch.json",), False),
    ],
)
def test_a_name_a_run_may_not_hold_is_refused_and_not_sent(parts, unsafe):
    assert bundle._unsafe_path(parts) is unsafe
    # The sender runs alone on the other machine and has a copy of the rule.
    assert agent._refused("/".join(parts)) is unsafe


def test_a_file_that_a_pull_refuses_does_not_end_it(store, tmp_path, capsys, monkeypatch):
    run = tt.init(project="p", argv=[])
    run.finish()
    root = Path(run.dir)
    (root / "artifacts" / "head").write_text("a layer", encoding="utf-8")
    (root / "artifacts" / "later.txt").write_text("kept", encoding="utf-8")
    # The shape of a short name Windows makes, which could be another file's.
    (root / "artifacts" / "early~1.bin").write_text("weights", encoding="utf-8")
    here = tmp_path / "here"
    remote = parse_url("local:" + str(store), name="lab")
    changed = pull_once(remote, home=here)
    copy = here / "runs" / root.name / "artifacts"
    assert (copy / "later.txt").read_text(encoding="utf-8") == "kept"
    assert not (copy / "head").exists()
    assert changed[root.name]["skipped"] == [["artifacts/early~1.bin", 7], ["artifacts/head", 7]]
    assert agent._refused("LAUNCH.JSON") and agent._refused("Control/stop")
    monkeypatch.setenv("TT_HOME", str(tmp_path / "again"))
    assert cli.main(["remote", "add", "lab", "local:" + str(store)]) == 0
    assert cli.main(["pull", "lab"]) == 0
    said = capsys.readouterr().err
    assert "artifacts/head (7 B) was not copied: a pull brings no file of that name" in said


def test_a_bundle_that_is_itself_a_repository_is_refused_and_never_made(store, tmp_path, capsys):
    run = tt.init(project="p", argv=[])
    run.finish()
    reader = RunReader(run.dir)
    plain = export_run(reader, tmp_path / "plain.zip")
    crafted = tmp_path / "crafted.zip"
    shutil.copy(plain, crafted)
    with zipfile.ZipFile(crafted, "a") as archive:
        archive.writestr("run/HEAD", "ref: refs/heads/main\n")
        archive.writestr("run/config", "[core]\n\tfsmonitor = echo\n")
        archive.writestr("run/objects/x", "")
        archive.writestr("run/refs/x", "")
    with pytest.raises(ValueError, match="unsafe path in bundle"):
        import_run(crafted, home=tmp_path / "other")
    assert not (tmp_path / "other").exists()
    # And an export leaves such a file out, so that what it writes can be imported.
    (reader.paths.artifacts_dir / "HEAD").write_text("x", encoding="utf-8")
    again = export_run(reader, tmp_path / "again.zip")
    assert "left artifacts/HEAD out of the bundle" in capsys.readouterr().err
    assert import_run(again, home=tmp_path / "other").id == run.id


@needs_git
def test_a_directory_laid_out_as_a_repository_is_not_taken_for_one(tmp_path):
    bare = tmp_path / "run"
    assert _git(tmp_path, "init", "-q", "--bare", str(bare)).returncode == 0
    if _git(bare, "-c", "safe.bareRepository=explicit", "rev-parse", "--git-dir").returncode == 0:
        pytest.skip("this git is older than 2.38 and has no such setting")
    result = _util.run_git(["rev-parse", "--git-dir"], bare)
    assert result is not None and result.returncode != 0
    assert provenance.read_only_git_info(bare) == {"available": False}


def _repository_with_a_filter(root: Path, marker: Path) -> None:
    root.mkdir()
    _git(root, "init", "-q")
    (root / ".gitattributes").write_text("*.txt filter=x\n", encoding="utf-8")
    (root / "a.txt").write_text("a\n", encoding="utf-8", newline="\n")
    _git(root, "add", ".")
    assert _git(root, "commit", "-q", "-m", "x").returncode == 0
    _git(root, "config", "filter.x.clean", f"echo ran >> '{marker.as_posix()}'; cat")
    # As in an unpacked archive: the times are not those git noted, so it reads the file.
    os.utime(root / "a.txt", (1, 1))


@needs_git
def test_repro_runs_no_filter_program_a_repository_names(store, tmp_path, monkeypatch):
    marker = tmp_path / "ran.txt"
    root = tmp_path / "project"
    _repository_with_a_filter(root, marker)
    commit = _git(root, "rev-parse", "HEAD").stdout.strip()
    reader = _by_hand(store, "r", {"state": "finished"})
    atomic_write_json(
        reader.paths.provenance_json,
        {"code": {"available": True, "commit": commit, "dirty": False}},
    )
    monkeypatch.chdir(root)
    checks = {c["name"]: c for c in lineage.reproduce(RunReader(reader.paths.root))["checks"]}
    assert not marker.exists(), "git started the program the repository's configuration names"
    assert checks["commit"]["status"] == "same"
    clean = checks["working tree clean"]
    assert clean["recorded"] is True and clean["status"] == "unknown"
    assert clean["note"].startswith("not compared")

    # Without that program the files are compared, and the answer is a real one.
    _git(root, "config", "--unset", "filter.x.clean")
    assert provenance.read_only_git_info(root) == {
        "available": True,
        "commit": commit,
        "dirty": False,
    }
    (root / "a.txt").write_text("changed\n", encoding="utf-8")
    assert provenance.read_only_git_info(root)["dirty"] is True
    # Git LFS is the user's own filter, and starts the extensions the repository names.
    _git(root, "config", "lfs.extension.x.clean", "echo")
    assert provenance.read_only_git_info(root)["dirty"] is None
    _git(root, "config", "--unset", "lfs.extension.x.clean")
    # A filter the user set for every repository is theirs, and does not stop the question.
    config = tmp_path / "user.gitconfig"
    config.write_text('[filter "x"]\n\tclean = cat\n', encoding="utf-8")
    monkeypatch.setenv("GIT_CONFIG_GLOBAL", str(config))
    assert provenance.read_only_git_info(root)["dirty"] is True

    # The control: the question a launch asks does start it.
    (root / "a.txt").write_text("a\n", encoding="utf-8", newline="\n")
    os.utime(root / "a.txt", (1, 1))
    _git(root, "config", "filter.x.clean", f"echo ran >> '{marker.as_posix()}'; cat")
    _util.run_git(["status", "--porcelain"], root)
    assert marker.exists()


@needs_git
def test_a_checked_out_submodule_leaves_a_clean_tree_unknown(tmp_path, monkeypatch):
    """Its files are not looked at, so nothing says that they are unchanged."""
    root = tmp_path / "project"
    inner = root / "inner"
    inner.mkdir(parents=True)
    for place in (inner, root):
        _git(place, "init", "-q")
        (place / "a.txt").write_text("a\n", encoding="utf-8", newline="\n")
        _git(place, "add", ".")
        assert _git(place, "commit", "-q", "-m", "x").returncode == 0
    assert provenance.read_only_git_info(root)["dirty"] is None
    # A name that is not read as git wrote it does not pass for one that is not checked out.
    ask = provenance.run_git

    def misread(args, cwd, *rest):
        result = ask(args, cwd, *rest)
        if args[0] == "ls-files":
            result.stdout = result.stdout.replace("inner", "inn\u00c3\u00a9r")
        return result

    monkeypatch.setattr(provenance, "run_git", misread)
    assert provenance.read_only_git_info(root)["dirty"] is None
    monkeypatch.undo()
    shutil.move(inner / ".git", tmp_path / "elsewhere")  # as before `git submodule update`
    assert provenance.read_only_git_info(root)["dirty"] is False
    (root / "a.txt").write_text("changed\n", encoding="utf-8")
    assert provenance.read_only_git_info(root)["dirty"] is True


@needs_git
def test_a_clean_tree_in_a_folder_with_an_accent_is_known_to_be_clean(tmp_path, monkeypatch):
    root = tmp_path / "Jos\u00e9"
    (root / "deep").mkdir(parents=True)
    _git(root, "init", "-q")
    (root / "deep" / "a.txt").write_text("a\n", encoding="utf-8", newline="\n")
    _git(root, "add", ".")
    assert _git(root, "commit", "-q", "-m", "x").returncode == 0
    # Outside UTF-8 mode, where Windows reads git's answer in the machine's own code page.
    script = (
        "import sys; from training_tracker.probes.provenance import read_only_git_info as ask; "
        "print(ask(sys.argv[1])['dirty'], ask(sys.argv[2])['dirty'])"
    )
    result = subprocess.run(
        [sys.executable, "-X", "utf8=0", "-c", script, str(root), str(root / "deep")],
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )
    assert result.stdout.split() == ["False", "False"], result.stdout + result.stderr
    # Inside `.git` there is no working tree to ask about.
    assert provenance.read_only_git_info(root / ".git") == {"available": False}
    # From outside, with the environment naming the repository, its commit is still known.
    monkeypatch.setenv("GIT_DIR", str(root / ".git"))
    monkeypatch.setenv("GIT_WORK_TREE", str(root))
    assert len(provenance.read_only_git_info(tmp_path)["commit"]) == 40


def test_repro_does_not_say_a_clean_tree_was_recorded_when_nothing_was(store):
    nothing = "the run recorded nothing about its code"
    outside = "the run was started outside a git repository and " + nothing[8:]
    for code, note in (
        ({}, nothing),
        (None, nothing),
        ({"available": True}, nothing),
        ({"available": False, "dirty": False}, outside),
    ):
        reader = _by_hand(store, "r", {"state": "failed"})
        atomic_write_json(reader.paths.provenance_json, {"code": code})
        checks = {c["name"]: c for c in lineage.reproduce(RunReader(reader.paths.root))["checks"]}
        clean = checks["working tree clean"]
        assert clean["recorded"] is None and clean["status"] == "unknown"
        assert clean["note"] == note


# --- what a run recorded does not drive the terminal ---------------------------------------------


@pytest.mark.parametrize("command", ["ls", "show", "trace", "repro", "verify", "analyses"])
def test_no_command_prints_a_runs_control_characters(store, capsys, command):
    title = "\x1b]0;owned\x07\x1b[2J"
    reader = _by_hand(store, "20260101-000000-aaaa", {"state": "finished"}, steps=[1])
    atomic_write_json(reader.paths.run_json, {**reader.meta(), "name": title, "project": title})
    atomic_write_json(
        reader.paths.provenance_json,
        {
            "code": {"available": True, "commit": title, "dirty": False},
            "command": {"argv": [title]},
            "environment": {"kind": title, "name": title, "fingerprint": title},
            "hardware": {"fingerprint": title, "gpu_driver": title},
            "seed": {"value": title},
        },
    )
    kept = reader.paths.root / "artifacts" / "analysis" / "20260101-000001-landscape"
    kept.mkdir(parents=True)
    atomic_write_json(kept / "result.json", {"kind": title, "title": title, "summary": title})
    argv = [command] if command == "ls" else [command, reader.id]
    try:
        cli.main(argv)
    except SystemExit as exc:
        print(exc.code)
    captured = capsys.readouterr()
    assert captured.out, "the command printed nothing, so this shows nothing"
    assert "\x1b" not in captured.out + captured.err and "\x07" not in captured.out + captured.err


def test_a_run_called_json_does_not_turn_the_escaping_off(store, capsys):
    reader = _by_hand(store, "20260101-000000-aaaa", {"state": "finished"}, steps=[1])
    atomic_write_json(
        reader.paths.run_json, {**reader.meta(), "name": "--json", "project": "\x1b[2J"}
    )
    assert cli.main(["show", "--", "--json"]) == 0
    out = capsys.readouterr().out
    assert "\\x1b[2J" in out and "\x1b" not in out


def test_what_goes_to_standard_error_is_escaped_as_well(store, capsys, monkeypatch):
    def warns(args):
        print("pull failed: \x1b[2J", file=sys.stderr)

    parser = cli.build_parser()
    monkeypatch.setattr(parser, "parse_args", lambda words: SimpleNamespace(func=warns))
    monkeypatch.setattr(cli, "build_parser", lambda: parser)
    assert cli.main(["pull", "x"]) == 0
    assert capsys.readouterr().err == "pull failed: \\x1b[2J\n"


def test_a_command_runs_where_there_are_no_standard_streams(store, monkeypatch):
    """As under `pythonw`, from the Windows task scheduler."""
    seen = []

    def speaks(args):
        print("to nobody")
        print("to nobody", file=sys.stderr)
        seen.append(True)

    parser = cli.build_parser()
    monkeypatch.setattr(parser, "parse_args", lambda words: SimpleNamespace(func=speaks))
    monkeypatch.setattr(cli, "build_parser", lambda: parser)
    monkeypatch.setattr(sys, "stdout", None)
    monkeypatch.setattr(sys, "stderr", None)
    assert cli.main(["ls"]) == 0 and seen


def test_json_keeps_a_control_character_as_json_writes_one(store, capsys):
    reader = _by_hand(store, "20260101-000000-aaaa", {"state": "finished"}, steps=[1])
    atomic_write_json(reader.paths.run_json, {**reader.meta(), "name": "a\x9b2J\x7f"})
    assert cli.main(["show", reader.id, "--json"]) == 0
    out = capsys.readouterr().out
    assert "\x9b" not in out and "\x7f" not in out
    assert "a\x9b2J\x7f" in json.dumps(json.loads(out), ensure_ascii=False)
    assert cli.main(["tag", reader.id, "--note", "b\x7f"]) == 0
    assert json.loads(capsys.readouterr().out)["note"] == "b\x7f"


def test_an_error_that_quotes_a_run_is_escaped_too(store, capsys, monkeypatch):
    def refuse(args):
        raise SystemExit("no such thing: \x1b[2J")

    parser = cli.build_parser()
    monkeypatch.setattr(parser, "parse_args", lambda words: SimpleNamespace(func=refuse))
    monkeypatch.setattr(cli, "build_parser", lambda: parser)
    with pytest.raises(SystemExit) as raised:
        cli.main(["trace", "x"])
    assert raised.value.code == "no such thing: \\x1b[2J"


def test_a_trainings_own_colours_reach_the_terminal(store, capfdbinary):
    code = "print('\\x1b[32mgreen\\x1b[0m')"
    assert cli.main(["run", "--", sys.executable, "-c", code]) == 0
    assert b"\x1b[32mgreen\x1b[0m" in capfdbinary.readouterr().out


# --- the last step is this session's, and is not a count -----------------------------------------


def test_a_resumed_run_that_is_killed_is_listed_at_its_own_last_step(store):
    script = store.parent / "train.py"
    script.write_text(
        textwrap.dedent(
            """
            import os
            import training_tracker as tt
            run = tt.init(project="p", argv=[])
            if run.resumed:
                run.log({"loss": 1.0}, step=20)
                run.flush()
                os._exit(3)
            run.log({"loss": 1.0}, step=10)
            run.finish()
            """
        ),
        encoding="utf-8",
    )
    command = [sys.executable, str(script)]
    first = launch(LaunchRequest(command=command, echo=False))
    assert RunReader(first.run_dir).status()["last_step"] == 10
    again = launch(LaunchRequest(command=command, echo=False, resume_dir=first.run_dir))
    assert again.state == "failed"
    assert summarize(RunReader(first.run_dir))["last_step"] == 20


def test_a_session_that_resumes_gives_up_the_step_of_the_one_before(store, monkeypatch):
    run = tt.init(project="p", argv=[])
    run.log({"loss": 1.0}, step=10)
    run.finish()
    assert RunReader(run.dir).status()["last_step"] == 10
    monkeypatch.setenv("TT_RESUME_FROM", Path(run.dir).name)
    again = tt.init(project="p", argv=[])
    again.log({"loss": 1.0}, step=20)
    again.flush()
    # What `tt stop --kill` finds when nothing else is left to write the end.
    status = RunReader(run.dir).status()
    assert status["last_step"] is None
    again.finish()
    assert RunReader(run.dir).status()["last_step"] == 20


def test_a_supervised_resume_that_does_not_start_gives_the_step_back(store, monkeypatch):
    run = tt.init(project="p", argv=[])
    run.log({"loss": 1.0}, step=10)
    run.finish()
    monkeypatch.setenv("TT_RESUME_FROM", Path(run.dir).name)
    again = tt.init(project="p", argv=[])
    assert RunReader(run.dir).status()["last_step"] is None
    # Under the launcher the end is the supervisor's to write, and it keeps what is there.
    again._abort_start({"type": "KeyboardInterrupt", "message": ""}, record=False)
    status = RunReader(run.dir).status()
    assert status["last_step"] == 10 and status["state"] == "running"


def test_a_log_entry_for_a_run_that_is_still_going_says_how_long_it_has_run(store):
    run = tt.init(project="p", argv=[])
    run.log({"loss": 1.0}, step=3)
    run.flush()
    entry = build_log_entry(RunReader(run.dir), None)
    run.finish()
    assert (
        "the last step logged was 3." in entry and "unknown" not in entry.split("Ran for")[1][:20]
    )


def test_a_log_entry_for_a_run_that_went_quiet_does_not_count_up_to_now(store):
    began = time.time() - 3 * 86400
    status = {"state": "running", "started_at": began, "pid": None}
    reader = _by_hand(store, "quiet", status, steps=[1, 599])
    for path in reader.paths.root.rglob("*"):
        os.utime(path, (began + 600, began + 600))
    entry = build_log_entry(RunReader(reader.paths.root), None)
    assert "Ran for about 10m" in entry, entry.split("Ran for")[1][:60]


def test_a_comparison_reads_the_last_step_of_a_killed_run_from_its_points(store):
    killed = _by_hand(store, "killed", {"state": "failed"}, steps=[1, 600])
    comparison = compare([killed])
    assert [row["last_step"] for row in comparison["runs"]] == [600]
    assert "| 600 |" in build_markdown([killed], "now", comparison)


def test_reports_name_the_last_step_and_do_not_count_steps(store):
    run = tt.init(project="p", argv=[])
    run.log({"loss": 1.0})  # one step taken, and it is step 0
    run.finish()
    reader = RunReader(run.dir)
    entry = build_log_entry(reader, None)
    assert "the last step logged was 0." in entry and "0 steps" not in entry
    comparison = compare([reader])
    assert "| Last step |" in build_markdown([reader], "now", comparison)
    page = build_html([reader], "now", comparison)
    assert ">Last step<" in page and ">Steps<" not in page
    # A run that was killed recorded no last step; the points it logged are read, as in `tt ls`.
    killed = _by_hand(store, "killed", {"state": "failed"}, steps=[1, 600])
    assert "the last step logged was 600." in build_log_entry(killed, None)
    silent = _by_hand(store, "silent", {"state": "failed"})
    assert "no step was logged." in build_log_entry(silent, None)


# --- the first script a reader copies, and the release that puts it on PyPI ----------------------


README = REPO_ROOT / "README.md"
TUTORIAL = REPO_ROOT / "docs/tutorial.md"
PUBLISH = REPO_ROOT / ".github/workflows/publish.yml"


@pytest.mark.parametrize("page", [README, TUTORIAL], ids=["readme", "tutorial"])
def test_the_documented_loop_stops_between_epochs(page):
    text = page.read_text(encoding="utf-8")
    loop = next(
        block for block in text.split("```") if "for epoch in" in block or "for _ in" in block
    )
    checks = [line for line in loop.splitlines() if line.strip().startswith("if run.should_stop()")]
    inner, outer = (len(line) - len(line.lstrip()) for line in checks)
    assert outer == inner - 4, "a `break` in the batch loop alone starts the next epoch"


@pytest.mark.skipif(sys.platform == "win32", reason="the step runs in the workflow's bash")
@pytest.mark.parametrize(
    ("kind", "name", "accepted"),
    [("tag", f"v{tt.__version__}", True), ("tag", "v9.9.9", False), ("branch", "main", False)],
)
def test_only_the_tag_of_this_version_is_published(kind, name, accepted):
    lines = PUBLISH.read_text(encoding="utf-8").splitlines()
    start = next(i for i, line in enumerate(lines) if "Check that the tag names" in line)
    body = next(i for i in range(start, len(lines)) if lines[i].strip() == "run: |") + 1
    end = next(i for i in range(body, len(lines)) if lines[i].startswith("      - "))
    result = subprocess.run(
        ["bash", "-e", "-c", textwrap.dedent("\n".join(lines[body:end]))],
        cwd=REPO_ROOT,
        env={**os.environ, "GITHUB_REF_TYPE": kind, "GITHUB_REF_NAME": name},
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )
    assert (result.returncode == 0) is accepted, result.stdout + result.stderr


def test_a_prerelease_is_not_published():
    text = PUBLISH.read_text(encoding="utf-8")
    assert "github.event_name == 'release' && !github.event.release.prerelease" in text
