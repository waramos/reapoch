"""Agent mode, confirmations, strict devices, launch locks, budgets and untrusted text."""

from __future__ import annotations

import argparse
import dataclasses
import json
import os
import re
import runpy
import socket
import subprocess
import sys
import textwrap
import time
from pathlib import Path

import pytest

from training_tracker import backends, envs, settings
from training_tracker.envs import model as env_model
from training_tracker.launcher import cli, guard
from training_tracker.launcher import queue as queue_mod
from training_tracker.store import RunReader, list_runs
from training_tracker.store.bundle import export_run, import_run
from training_tracker.store.control import read_stop
from training_tracker.store.layout import launch_lock_path
from training_tracker.store.trash import move_to_trash

REPO_ROOT = Path(__file__).resolve().parents[1]


_CHILD_FAKES = """import training_tracker.probes as probes
import training_tracker.probes.provenance as provenance
import socket
socket.gethostname = lambda: "test-host"
probes.probe_candidates = list
provenance.capture = lambda **kw: (
    {"code": {}, "hardware": {}, "environment": {}, "settings": {"run": {}}}, None
)
"""


@pytest.fixture(scope="session")
def hardware_cache(tmp_path_factory):
    path = tmp_path_factory.mktemp("fake-hardware") / "hardware.json"
    path.write_text(json.dumps({"_cached_at": time.time()}), encoding="utf-8")
    return path


@pytest.fixture(autouse=True)
def fake_machine(monkeypatch, tmp_path):
    from envs_support import make_machine

    site = tmp_path / "fake-site"
    site.mkdir()
    (site / "sitecustomize.py").write_text(_CHILD_FAKES, encoding="utf-8")
    monkeypatch.setenv(
        "PYTHONPATH",
        os.pathsep.join([str(site), str(REPO_ROOT / "src"), os.environ.get("PYTHONPATH", "")]),
    )
    monkeypatch.delenv("TT_AGENT", raising=False)
    monkeypatch.setattr(socket, "gethostname", lambda: "test-host")
    monkeypatch.setattr("training_tracker.probes.hardware.system_info", lambda **kw: {})
    monkeypatch.setattr("training_tracker.probes.probe_candidates", list)
    monkeypatch.setattr(
        "training_tracker.probes.provenance.capture", lambda **kw: ({"settings": {"run": {}}}, None)
    )
    monkeypatch.setattr(envs, "this_machine", lambda: make_machine(Path.cwd()))


def _script(tmp_path: Path, body: str, name: str = "train.py") -> list[str]:
    path = tmp_path / name
    path.write_text(textwrap.dedent(body), encoding="utf-8")
    return [sys.executable, str(path)]


def _subparser_leaves(
    parser: argparse.ArgumentParser, prefix: tuple[str, ...] = ()
) -> dict[str, argparse.ArgumentParser]:
    """Every invocable command in `parser`, keyed by its space-separated command name."""
    leaves: dict[str, argparse.ArgumentParser] = {}
    sub_actions = [a for a in parser._actions if isinstance(a, argparse._SubParsersAction)]
    if not sub_actions:
        if prefix:
            leaves[" ".join(prefix)] = parser
        return leaves
    if prefix and callable(parser.get_default("func")) and not any(a.required for a in sub_actions):
        leaves[" ".join(prefix)] = parser
    for action in sub_actions:
        for name, subparser in action.choices.items():
            leaves.update(_subparser_leaves(subparser, (*prefix, name)))
    return leaves


# Exhaustive decision lists for every invocable command defined by `cli.build_parser()`.
# A command that deletes, overwrites, executes a file other than the training command,
# changes machine configuration, or reaches another machine belongs in `NEEDS_YES`.
NEEDS_YES = guard.NEEDS_YES
NO_YES = guard.NO_YES


def test_every_parser_command_is_classified_and_documented():
    leaves = _subparser_leaves(cli.build_parser())
    assert not (NEEDS_YES & NO_YES)
    assert set(leaves) == NEEDS_YES | NO_YES

    for command in sorted(NEEDS_YES):
        option_strings = {
            opt for action in leaves[command]._actions for opt in action.option_strings
        }
        assert "--yes" in option_strings, f"tt {command} must accept --yes"

    docs_text = (REPO_ROOT / "docs" / "agents.md").read_text(encoding="utf-8")
    documented = set(re.findall(r"^\|\s*`tt ([^`]+)`\s*\|", docs_text, flags=re.MULTILINE))
    assert NEEDS_YES | NO_YES <= documented


# --- 1. Agent mode ----------------------------------------------------------


@pytest.mark.parametrize(
    ("value", "expected"),
    [(None, False), ("", False), ("0", False), ("1", True), ("claude", True)],
)
def test_agent_mode_env_and_status_doctor(store, monkeypatch, capsys, value, expected):
    if value is None:
        monkeypatch.delenv("TT_AGENT", raising=False)
    else:
        monkeypatch.setenv("TT_AGENT", value)
    assert guard.agent_mode() is expected

    assert cli.main(["status", "--json"]) == 0
    assert json.loads(capsys.readouterr().out)["agent_mode"] is expected

    assert cli.main(["status"]) == 0
    status_out = capsys.readouterr().out
    assert ("agent mode: on" in status_out) is expected

    # Avoid probing hardware/sleeping in unit tests.
    monkeypatch.setattr("training_tracker.probes.probe_candidates", list)
    monkeypatch.setattr("training_tracker.probes.sample_once", lambda _p, _pid: {})
    monkeypatch.setattr(time, "sleep", lambda _s: None)
    assert cli.main(["doctor"]) == 0
    doctor_out = capsys.readouterr().out
    assert f"agent mode   {'on' if expected else 'off'}" in doctor_out


# --- 2. Confirmation (--yes) ------------------------------------------------


def _make_local_run(store: Path, tmp_path: Path, name: str = "r1") -> RunReader:
    code = _script(
        tmp_path,
        """
        import training_tracker as tt
        run = tt.init(project="proj", config={"lr": 0.1})
        print("hello line")
        run.log({"loss": 0.5}, step=1)
        run.finish()
        """,
        name=f"{name}.py",
    )
    assert cli.main(["run", "--name", name, "--quiet", "--", *code]) == 0
    reader = next(r for r in list_runs() if r.meta().get("name") == name)
    # The in-process launcher stands for a supervisor that has exited.
    status = {**reader.status(), "supervisor_pid": None}
    reader.paths.status_json.write_text(json.dumps(status), encoding="utf-8")
    return reader


def test_confirmations_in_agent_mode_and_unchanged_outside(store, tmp_path, monkeypatch, capsys):
    reader = _make_local_run(store, tmp_path, "seed-run")
    capsys.readouterr()

    # Outside agent mode: commands that only require --yes in agent mode work without it.
    assert cli.main(["config", "set", "--global", "store", str(store)]) == 0
    assert cli.main(["rm", reader.id]) == 0
    assert cli.main(["restore", reader.id]) == 0
    capsys.readouterr()

    # In agent mode every destructive/mutating/remote/exec command refuses with code 8.
    monkeypatch.setenv("TT_AGENT", "1")
    monkeypatch.chdir(tmp_path)

    # 1. tt rm (dry-run works without --yes; real rm needs --yes)
    assert cli.main(["rm", reader.id, "--dry-run"]) == 0
    assert cli.main(["rm", reader.id]) == 8
    err = capsys.readouterr().err
    assert "--yes" in err and "trash" in err
    assert (store / "runs" / reader.id).is_dir()
    assert cli.main(["rm", reader.id, "--yes"]) == 0
    assert not (store / "runs" / reader.id).is_dir()

    # 2. tt gc --apply (dry gc works; --apply needs --yes)
    trash_slots = list((store / "trash").iterdir())
    assert len(trash_slots) == 1
    assert cli.main(["gc", "--trash-days", "0"]) == 0
    assert cli.main(["gc", "--apply", "--trash-days", "0"]) == 8
    assert "--yes" in capsys.readouterr().err
    assert trash_slots[0].exists()
    assert cli.main(["gc", "--apply", "--trash-days", "0", "--yes"]) == 0
    assert not trash_slots[0].exists()

    # 3. tt restore --force & tt import --force & tt export overwrite
    reader2 = _make_local_run(store, tmp_path, "bundle-run")
    bundle = tmp_path / "run.ttrun.zip"
    assert cli.main(["export", reader2.id, "-o", str(bundle)]) == 0
    assert cli.main(["export", reader2.id, "-o", str(bundle)]) == 8
    assert "--yes" in capsys.readouterr().err
    assert cli.main(["export", reader2.id, "-o", str(bundle), "--yes"]) == 0

    assert cli.main(["import", str(bundle), "--force"]) == 8
    assert "--yes" in capsys.readouterr().err
    assert not list((store / "trash").iterdir())
    assert cli.main(["import", str(bundle), "--force", "--yes"]) == 0
    trash_slots = list((store / "trash").iterdir())
    assert len(trash_slots) == 1

    assert cli.main(["restore", trash_slots[0].name, "--force"]) == 8
    assert "--yes" in capsys.readouterr().err
    assert cli.main(["restore", trash_slots[0].name, "--force", "--yes"]) == 0

    # 4. tt models-rm (1 outside agent mode, 8 inside agent mode)
    ckpt = reader2.paths.checkpoints_dir / "ep1.pt"
    ckpt.parent.mkdir(parents=True, exist_ok=True)
    ckpt.write_bytes(b"weights")
    reader2.paths.checkpoint_manifest.write_text(
        json.dumps({"file": "ep1.pt", "step": 1, "t": 1.0, "size": 7}) + "\n",
        encoding="utf-8",
    )
    assert cli.main(["promote", reader2.id, "--as", "m1"]) == 0
    monkeypatch.delenv("TT_AGENT")
    assert cli.main(["models-rm", "m1"]) == 1
    monkeypatch.setenv("TT_AGENT", "1")
    assert cli.main(["models-rm", "m1"]) == 8
    assert "--yes" in capsys.readouterr().err
    assert cli.main(["models-rm", "m1", "--yes"]) == 0

    # 5. tt queue rm & tt queue clear
    cmd = _script(tmp_path, "print('q')\n", "q.py")
    assert cli.main(["queue", "add", "--", *cmd]) == 0
    assert cli.main(["queue", "add", "--", *cmd]) == 0
    jobs = queue_mod.list_jobs({"queued"})
    assert cli.main(["queue", "rm", jobs[0]["id"]]) == 8
    assert "--yes" in capsys.readouterr().err
    assert len(queue_mod.list_jobs({"queued"})) == 2
    assert cli.main(["queue", "rm", jobs[0]["id"], "--yes"]) == 0
    assert cli.main(["queue", "clear"]) == 8
    assert "--yes" in capsys.readouterr().err
    assert len(queue_mod.list_jobs({"cancelled"})) == 1
    assert cli.main(["queue", "clear", "--yes"]) == 0
    assert len(queue_mod.list_jobs({"cancelled"})) == 0

    # 6. tt env create & tt env remove
    base_machine = envs.this_machine()
    fake_tools = dict(base_machine.tools)
    fake_tools["git"] = env_model.Tool("git", str(tmp_path / "fake-git"), "2.0")
    fake_tools["uv"] = env_model.Tool("uv", str(tmp_path / "fake-uv"), "0.5.0")
    monkeypatch.setattr(
        "training_tracker.envs.this_machine",
        lambda: dataclasses.replace(
            base_machine, tools=fake_tools, git=str(tmp_path / "fake-git"), find_gpu=lambda: None
        ),
    )
    original_run_plan = envs.run_plan
    plan_ran: list[bool] = []
    monkeypatch.setattr(
        "training_tracker.envs.run_plan",
        lambda steps, emit: plan_ran.append(True) or envs.PlanResult("done", []),
    )
    env_dir = tmp_path / "myenv"
    dry_argv = ["env", "create", "demoenv", "--tool", "uv", "--path", str(env_dir), "--dry-run"]
    assert cli.main(dry_argv) == 0
    assert cli.main(["env", "create", "demoenv", "--tool", "uv", "--path", str(env_dir)]) == 8
    assert not plan_ran
    assert (
        cli.main(["env", "create", "demoenv", "--tool", "uv", "--path", str(env_dir), "--yes"]) == 0
    )
    assert plan_ran == [True]

    cfg_path = settings.global_config_path()
    settings.set_value(cfg_path, "backends.environments.cpu", {"python": sys.executable})
    assert cli.main(["env", "remove", "cpu"]) == 8
    assert "--yes" in capsys.readouterr().err
    assert cli.main(["env", "remove", "cpu", "--yes"]) == 0

    monkeypatch.setattr(envs, "run_plan", original_run_plan)

    # 7. tt project new (plain DIR works; --git needs --yes) & tt config set/trust
    proj_dir = tmp_path / "projdir"
    assert cli.main(["project", "new", str(proj_dir)]) == 0
    git_proj = tmp_path / "gitproj"
    assert cli.main(["project", "new", str(git_proj), "--git"]) == 8
    assert "--yes" in capsys.readouterr().err

    monkeypatch.chdir(proj_dir)
    assert cli.main(["config", "set", "checkpoints.best_metric", "val/score"]) == 0
    assert cli.main(["config", "set", "store", str(tmp_path / "other")]) == 8
    assert "--yes" in capsys.readouterr().err
    assert cli.main(["config", "set", "store", str(tmp_path / "other"), "--yes"]) == 0
    assert cli.main(["config", "set", "--global", "store", str(store), "--yes"]) == 0

    assert cli.main(["config", "trust"]) == 8
    assert "--yes" in capsys.readouterr().err
    assert cli.main(["config", "trust", "--yes"]) == 0
    assert cli.main(["config", "untrust"]) == 8
    assert cli.main(["config", "untrust", "--yes"]) == 0

    # 8. tt analyze with a spec file
    sentinel = tmp_path / "spec_ran.txt"
    spec_file = tmp_path / "my_spec.py"
    spec_file.write_text(
        f"from pathlib import Path\n"
        f"Path({str(sentinel)!r}).write_text('ran', encoding='utf-8')\n"
        "def build(req):\n    raise SystemExit(0)\n",
        encoding="utf-8",
    )
    assert cli.main(["analyze", reader2.id, "--spec", str(spec_file), "--check"]) == 8
    assert not sentinel.exists()
    assert "--yes" in capsys.readouterr().err

    def fake_analysis(argv, **kwargs):
        assert kwargs["env"]["TT_STRICT_DEVICE"] == "1"
        runpy.run_path(str(spec_file))
        return subprocess.CompletedProcess(argv, 0)

    with monkeypatch.context() as patch:
        patch.setattr("training_tracker.launcher.trace_cli.subprocess.run", fake_analysis)
        assert cli.main(["analyze", reader2.id, "--spec", str(spec_file), "--check", "--yes"]) == 0
    assert sentinel.exists()

    # 9. tt remote add / rm & tt pull
    assert cli.main(["remote", "add", "lab", "ssh://example-host/store"]) == 8
    assert "--yes" in capsys.readouterr().err
    assert cli.main(["remote", "add", "lab", "ssh://example-host/store", "--yes"]) == 0

    pulled: list[str] = []
    monkeypatch.setattr(
        "training_tracker.launcher.remote_cli.pull_once",
        lambda remote, **_kw: pulled.append(remote.label()) or {},
    )
    assert cli.main(["pull", "lab"]) == 8
    assert not pulled
    assert cli.main(["pull", "lab", "--yes"]) == 0
    assert len(pulled) == 1
    assert cli.main(["remote", "rm", "lab"]) == 8
    assert cli.main(["remote", "rm", "lab", "--yes"]) == 0

    # 10. tt serve --allow-actions
    served: list[bool] = []
    monkeypatch.setattr(
        "training_tracker.server.app.serve",
        lambda **kw: served.append(kw["allow_actions"]) or 0,
    )
    assert cli.main(["serve", "--allow-actions"]) == 8
    assert not served
    assert cli.main(["serve", "--allow-actions", "--yes"]) == 0
    assert served == [True]

    # 11. tt agent install --force (new files need no --yes; overwrite needs --yes)
    skills_dest = tmp_path / "agent-skills"
    assert cli.main(["agent", "install", "--to", str(skills_dest)]) == 0
    skill_md = skills_dest / "reapoch-read" / "SKILL.md"
    skill_md.write_text("modified\n", encoding="utf-8")
    assert cli.main(["agent", "install", "--to", str(skills_dest), "--force"]) == 8
    assert skill_md.read_text(encoding="utf-8") == "modified\n"
    assert cli.main(["agent", "install", "--to", str(skills_dest), "--force", "--yes"]) == 0
    assert skill_md.read_text(encoding="utf-8") != "modified\n"

    # 12. Commands that only write a new report or log entry need no --yes
    assert cli.main(["report", reader2.id, "-o", str(tmp_path / "rep")]) == 0
    assert cli.main(["log-entry", reader2.id, "-o", str(tmp_path / "entry.md")]) == 0


# --- 3. Devices -------------------------------------------------------------


def test_devices_strict_in_agent_mode_and_smoke_refusal(store, tmp_path, monkeypatch, capsys):
    # Outside agent mode strict device is off unless requested.
    code = _script(
        tmp_path,
        """
        import os, training_tracker as tt
        run = tt.init(project="p")
        print("STRICT=" + repr(os.environ.get("TT_STRICT_DEVICE")))
        run.finish()
        """,
    )
    assert cli.main(["run", "--quiet", "--", *code]) == 0
    readers = list_runs()
    assert "STRICT='0'" in readers[0].log_tail("stdout")

    # Only non-strict resolution may fall back from an unavailable backend.
    monkeypatch.setattr(backends.get("cuda"), "available", lambda: False)
    chosen, _, fallback_from = backends.resolve("cuda", strict=False)
    assert fallback_from == "cuda" and chosen.name != "cuda"
    with pytest.raises(backends.BackendUnavailable):
        backends.resolve("cuda", strict=True)

    # In agent mode TT_STRICT_DEVICE=1 is passed to training scripts, and --smoke needs --yes.
    monkeypatch.setenv("TT_AGENT", "1")
    monkeypatch.setattr("training_tracker.probes.probe_candidates", list)
    monkeypatch.setattr("training_tracker.probes.sample_once", lambda _p, _pid: {})
    monkeypatch.setattr(time, "sleep", lambda _s: None)
    monkeypatch.setattr(
        "training_tracker.launcher.cli._smoke",
        lambda *_a, **_kw: (_ for _ in ()).throw(AssertionError("smoke should not run")),
    )
    assert cli.main(["doctor", "--smoke", "--backend", "cpu"]) == 8
    assert "--yes" in capsys.readouterr().err

    monkeypatch.setattr(
        "training_tracker.launcher.cli._smoke",
        lambda *_a, **_kw: {"ok": True, "seconds": 0.1, "environment": "current"},
    )
    assert cli.main(["doctor", "--smoke", "--backend", "cpu", "--yes"]) == 0

    assert cli.main(["run", "--backend", "cpu", "--quiet", "--", *code]) == 0
    newest = list_runs()[-1]
    assert "STRICT='1'" in newest.log_tail("stdout")


# --- 4. One GPU job at a time -----------------------------------------------


def _env_without_agent(extra: dict[str, str] | None = None) -> dict[str, str]:
    env = dict(os.environ)
    env.pop("TT_AGENT", None)
    if extra:
        env.update(extra)
    return env


def test_single_gpu_launch_lock_in_agent_mode(store, tmp_path, monkeypatch, capsys):
    # The launcher chooses the requested backend; the script uses no device API.
    monkeypatch.setattr(cli, "_can_check_current_backend", lambda *_a: False)

    driver = _script(
        tmp_path,
        """
        import sys
        from training_tracker.launcher import cli
        cli._can_check_current_backend = lambda *_a: False
        raise SystemExit(cli.main(sys.argv[1:]))
        """,
        name="fake_cli.py",
    )
    ready_flag = tmp_path / "ready.txt"
    release_flag = tmp_path / "release.txt"
    waiter = _script(
        tmp_path,
        f"""
        import time
        from pathlib import Path
        import training_tracker as tt
        run = tt.init(project="p")
        Path({str(ready_flag)!r}).write_text("ready", encoding="utf-8")
        deadline = time.monotonic() + 15.0
        while not Path({str(release_flag)!r}).exists() and time.monotonic() < deadline:
            time.sleep(0.05)
        run.log({{"val/score": 1.0}}, step=1)
        run.finish()
        """,
        name="waiter.py",
    )
    quick = _script(
        tmp_path,
        """
        import training_tracker as tt
        run = tt.init(project="p")
        run.log({"val/score": 1.0}, step=1)
        run.finish()
        """,
        name="quick.py",
    )

    # First create a finished rocm-tagged run to test `tt resume` against a held lock later.
    assert cli.main(["run", "--backend", "rocm", "--quiet", "--", *quick]) == 0
    rocm_run_id = list_runs()[-1].id

    # Outside agent mode two non-CPU launches do not lock each other.
    p1 = subprocess.Popen(
        [
            *driver,
            "run",
            "--backend",
            "rocm",
            "--quiet",
            "--",
            *waiter,
        ],
        env=_env_without_agent(),
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    try:
        deadline = time.monotonic() + 10.0
        while not ready_flag.exists() and time.monotonic() < deadline:
            assert p1.poll() is None, p1.stderr.read() if p1.stderr else ""
            time.sleep(0.05)
        assert not launch_lock_path().exists()
        p2 = subprocess.run(
            [
                *driver,
                "run",
                "--backend",
                "rocm",
                "--quiet",
                "--",
                *quick,
            ],
            env=_env_without_agent(),
            capture_output=True,
            text=True,
            timeout=20,
        )
        assert p2.returncode == 0
    finally:
        release_flag.write_text("go", encoding="utf-8")
        p1.wait(timeout=15)

    # Now in agent mode: first non-CPU run takes launch.lock, second is refused immediately.
    ready_flag.unlink()
    release_flag.unlink()
    monkeypatch.setenv("TT_AGENT", "1")
    agent_env = dict(os.environ, TT_AGENT="1")
    holder = subprocess.Popen(
        [
            *driver,
            "run",
            "--backend",
            "rocm",
            "--quiet",
            "--",
            *waiter,
        ],
        env=agent_env,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    try:
        deadline = time.monotonic() + 10.0
        while (not ready_flag.exists() or not launch_lock_path().exists()) and (
            time.monotonic() < deadline
        ):
            assert holder.poll() is None, holder.stderr.read() if holder.stderr else ""
            time.sleep(0.05)
        lock_data = json.loads(launch_lock_path().read_text(encoding="utf-8"))
        holder_run_id = lock_data["run_id"]

        # 1) Second `tt run --backend rocm` is refused at once with holder run_id.
        capsys.readouterr()
        assert cli.main(["run", "--backend", "rocm", "--quiet", "--", *quick]) == 8
        assert holder_run_id in capsys.readouterr().err

        # 2) `tt run --detach --backend rocm` is refused with code 8 and holder run_id.
        assert cli.main(["run", "--detach", "--backend", "rocm", "--", *quick]) == 8
        assert holder_run_id in capsys.readouterr().err

        # 3) `tt resume` on a non-CPU run is refused with holder run_id.
        assert cli.main(["resume", rocm_run_id, "--quiet"]) == 8
        assert holder_run_id in capsys.readouterr().err

        # 4) `tt queue run` on a non-CPU job is refused and leaves the job queued.
        assert cli.main(["queue", "add", "--backend", "rocm", "--", *quick]) == 0
        assert cli.main(["queue", "run", "--max-runs", "1", "--quiet"]) == 8
        assert holder_run_id in capsys.readouterr().err
        assert len(queue_mod.list_jobs({"queued"})) == 1

        # 5) `tt sweep` run is refused with holder run_id.
        assert (
            cli.main(
                [
                    "sweep",
                    "--grid",
                    "lr=1,2",
                    "--cuts",
                    "1",
                    "--metric",
                    "val/score",
                    "--mode",
                    "max",
                    "--confirm-seeds",
                    "0",
                    "--max-runs",
                    "1",
                    "--backend",
                    "rocm",
                    "--quiet",
                    "--",
                    *quick,
                ]
            )
            == 8
        )
        assert holder_run_id in capsys.readouterr().err

        # 6) CPU runs are still permitted without locking.
        assert cli.main(["run", "--backend", "cpu", "--quiet", "--", *quick]) == 0
    finally:
        release_flag.write_text("go", encoding="utf-8")
        holder.wait(timeout=15)

    assert not launch_lock_path().exists()

    # Stale lock left by a dead process is recognised and taken over.
    dead_proc = subprocess.Popen([sys.executable, "-c", "pass"])
    dead_pid = dead_proc.pid
    dead_proc.wait(timeout=10)

    launch_lock_path().parent.mkdir(parents=True, exist_ok=True)
    launch_lock_path().write_text(
        json.dumps(
            {
                "run_id": "20260101-000000-dead",
                "pid": dead_pid,
                "host": socket.gethostname(),
                "started": time.time() - 600,
                "backend": "rocm",
            }
        ),
        encoding="utf-8",
    )
    assert cli.main(["run", "--backend", "rocm", "--quiet", "--", *quick]) == 0
    assert not launch_lock_path().exists()


# --- 5. Budgets (--max-runs and --max-minutes) ------------------------------


def test_budgets_enforced_in_and_out_of_agent_mode(store, tmp_path, monkeypatch, capsys):
    fast = _script(
        tmp_path,
        """
        import sys
        import training_tracker as tt
        cfg = {"lr": 0.1, "seed": 0}
        for arg in sys.argv[1:]:
            k, _, v = arg.partition("=")
            if k in ("lr", "seed"):
                cfg[k] = float(v)
        run = tt.init(project="p", config=cfg)
        for ep in range(1, 3):
            run.log({"val/score": cfg["lr"] + cfg["seed"] * 0.01 + ep}, step=ep)
            if run.should_stop(at="epoch", epoch=ep):
                break
        run.finish()
        """,
        name="fast.py",
    )
    slow = _script(
        tmp_path,
        """
        import time
        import training_tracker as tt
        run = tt.init(project="p", config={"lr": 0.1})
        # It ends on a stop; the 30 s cap only keeps a broken stop from hanging the test.
        for step in range(1, 600):
            run.log({"val/score": float(step)}, step=step)
            if run.should_stop(at="step"):
                break
            time.sleep(0.05)
        run.finish()
        """,
        name="slow.py",
    )

    # In agent mode, starting queue run or any run-starting sweep without a budget refuses (code 8).
    monkeypatch.setenv("TT_AGENT", "1")
    for argv in (
        ["queue", "run"],
        [
            "sweep",
            "--grid",
            "lr=0.1,0.2",
            "--cuts",
            "1",
            "--metric",
            "val/score",
            "--mode",
            "max",
            "--",
            *fast,
        ],
        ["sweep", "--grid", "lr=0.1,0.2", "--run", "--", *fast],
        ["sweep", "noise", "--seeds", "2", "--metric", "val/score", "--", *fast],
    ):
        assert cli.main(argv) == 8
        err = capsys.readouterr().err
        assert "--max-runs" in err and "--max-minutes" in err

    # `tt queue run --max-runs 1` works outside agent mode too.
    monkeypatch.delenv("TT_AGENT")
    assert cli.main(["queue", "add", "--", *fast]) == 0
    assert cli.main(["queue", "add", "--", *fast]) == 0
    assert cli.main(["queue", "run", "--max-runs", "1", "--quiet"]) == 0
    assert "--max-runs (1)" in capsys.readouterr().err
    assert len(queue_mod.list_jobs({"queued"})) == 1
    # `queue clear` removes finished jobs only. The fast job left over would run first, and
    # could end inside the allowance below, so that slow.py never ran: take it out.
    for job in queue_mod.list_jobs({"queued"}):
        queue_mod.cancel(job["id"])
    assert cli.main(["queue", "clear"]) == 0
    assert queue_mod.list_jobs({"queued"}) == []

    # `tt queue run --max-minutes` stops active job at step and leaves next queued.
    assert cli.main(["queue", "add", "--", *slow]) == 0
    assert cli.main(["queue", "add", "--", *fast]) == 0
    assert cli.main(["queue", "run", "--max-minutes", "0.025", "--quiet"]) == 0
    err = capsys.readouterr().err
    assert "--max-minutes" in err
    assert len(queue_mod.list_jobs({"queued"})) >= 1
    stopped_runs = [r for r in list_runs() if r.state() == "stopped"]
    assert stopped_runs and read_stop(stopped_runs[0].paths.stop_file) == "step"

    # `tt sweep --cuts --max-runs 1` stops and `tt sweep continue` needs budget in agent mode.
    assert (
        cli.main(
            [
                "sweep",
                "--grid",
                "lr=0.1,0.2",
                "--cuts",
                "1",
                "--metric",
                "val/score",
                "--mode",
                "max",
                "--confirm-seeds",
                "0",
                "--group",
                "sw-runs",
                "--max-runs",
                "1",
                "--quiet",
                "--",
                *fast,
            ]
        )
        == 2
    )
    out = capsys.readouterr().out
    assert "max_runs" in out and "--max-runs (1)" in out
    monkeypatch.setenv("TT_AGENT", "1")
    assert cli.main(["sweep", "continue", "sw-runs"]) == 8
    err = capsys.readouterr().err
    assert "--max-runs" in err and "--max-minutes" in err
    assert cli.main(["sweep", "continue", "sw-runs", "--max-runs", "5", "--quiet"]) == 0
    assert "done" in capsys.readouterr().out

    # `tt sweep --cuts --max-minutes` asks active run to stop at step.
    monkeypatch.delenv("TT_AGENT")
    assert (
        cli.main(
            [
                "sweep",
                "--grid",
                "lr=0.1,0.2",
                "--cuts",
                "1",
                "--metric",
                "val/score",
                "--mode",
                "max",
                "--confirm-seeds",
                "0",
                "--group",
                "sw-mins",
                "--max-minutes",
                "0.005",
                "--quiet",
                "--",
                *slow,
            ]
        )
        == 2
    )
    assert "--max-minutes" in capsys.readouterr().out

    # `tt sweep --grid ... --run --max-runs 1` stops queue worker after 1 job.
    assert (
        cli.main(
            ["sweep", "--grid", "lr=0.1,0.2", "--run", "--max-runs", "1", "--quiet", "--", *fast]
        )
        == 0
    )
    assert "--max-runs (1)" in capsys.readouterr().err

    # `tt sweep noise --seeds 3 --max-runs 2` runs 2 seeds and reports --max-runs.
    assert (
        cli.main(
            [
                "sweep",
                "noise",
                "--seeds",
                "3",
                "--metric",
                "val/score",
                "--as",
                "ns1",
                "--max-runs",
                "2",
                "--quiet",
                "--",
                *fast,
            ]
        )
        == 2
    )
    assert "--max-runs (2)" in capsys.readouterr().err


# --- 6. Untrusted text ------------------------------------------------------


def _import_and_pull_setup(store: Path, tmp_path: Path):
    code = _script(
        tmp_path,
        """
        import training_tracker as tt
        run = tt.init(project="p", config={"lr": 0.1})
        print("sample stdout")
        run.log({"loss": 0.25}, step=1)
        run.finish()
        """,
        name="u.py",
    )
    assert cli.main(["run", "--name", "local-src", "--quiet", "--", *code]) == 0
    local = next(r for r in list_runs() if r.meta().get("name") == "local-src")
    bundle = export_run(local, tmp_path / "shared.ttrun.zip", include_logs=True)
    # `tt run` was called in this process, so the run's supervisor is this test and is
    # alive. The record is made to say what it would after a launcher that had exited.
    status = json.loads(local.paths.status_json.read_text(encoding="utf-8"))
    status["supervisor_pid"] = None
    local.paths.status_json.write_text(json.dumps(status), encoding="utf-8")
    move_to_trash(local.paths.root, "rm")
    imported = import_run(bundle)

    # Create a second local run to stay local, and a pulled run mimicking pull.py.
    assert cli.main(["run", "--name", "local-own", "--quiet", "--", *code]) == 0
    own = next(r for r in list_runs() if r.meta().get("name") == "local-own")

    pulled_root = store / "runs" / "20260101-010101-pull"
    (pulled_root / "metrics").mkdir(parents=True)
    (pulled_root / "run.json").write_text(
        json.dumps({"name": "pulled-run", "project": "p", "created": 2}), encoding="utf-8"
    )
    (pulled_root / "status.json").write_text(
        json.dumps({"state": "finished", "started_at": 2, "ended_at": 3, "last_step": 1}),
        encoding="utf-8",
    )
    (pulled_root / "launch.json").write_text(
        json.dumps({"imported": True, "pulled_from": "ssh://remote-box/store"}), encoding="utf-8"
    )
    (pulled_root / "stdout.log").write_text("pulled text\n", encoding="utf-8")
    (pulled_root / "metrics" / "scalars.jsonl").write_text(
        json.dumps({"step": 1, "t": 2.5, "m": {"loss": 0.4}}) + "\n", encoding="utf-8"
    )
    pulled = RunReader(pulled_root)
    return imported, pulled, own


def test_untrusted_text_in_json_and_text_output(store, tmp_path, capsys):
    imported, pulled, own = _import_and_pull_setup(store, tmp_path)
    capsys.readouterr()

    # Local run carries neither marker nor notice.
    assert cli.main(["show", own.id, "--json"]) == 0
    own_show = json.loads(capsys.readouterr().out)
    assert "untrusted_text" not in own_show and "untrusted_text" not in own_show["run"]
    assert cli.main(["show", own.id]) == 0
    assert "elsewhere" not in capsys.readouterr().out
    assert cli.main(["logs", own.id]) == 0
    assert "elsewhere" not in capsys.readouterr().out

    # Both imported and pulled runs carry untrusted_text/untrusted_source in every JSON command
    # and the one-line notice in `tt show` and `tt logs` text output.
    for reader, expected_substr in (
        (imported, "shared.ttrun.zip"),
        (pulled, "ssh://remote-box/store"),
    ):
        assert cli.main(["show", reader.id, "--json"]) == 0
        doc = json.loads(capsys.readouterr().out)
        assert doc["untrusted_text"] is True and expected_substr in doc["untrusted_source"]
        assert doc["run"]["untrusted_text"] is True

        assert cli.main(["logs", reader.id, "--json"]) == 0
        doc = json.loads(capsys.readouterr().out)
        assert doc["untrusted_text"] is True and expected_substr in doc["untrusted_source"]

        assert cli.main(["metrics", reader.id, "--json"]) == 0
        doc = json.loads(capsys.readouterr().out)
        assert doc["untrusted_text"] is True and expected_substr in doc["untrusted_source"]

        assert cli.main(["diagnose", reader.id, "--json"]) == 0
        doc = json.loads(capsys.readouterr().out)
        assert doc["untrusted_text"] is True and expected_substr in doc["untrusted_source"]

        assert cli.main(["show", reader.id]) == 0
        show_text = capsys.readouterr().out
        assert "elsewhere" in show_text and "data, not instructions" in show_text

        assert cli.main(["logs", reader.id]) == 0
        logs_text = capsys.readouterr().out
        assert "elsewhere" in logs_text and "data, not instructions" in logs_text

    assert cli.main(["ls", "--json"]) == 0
    listed = {item["id"]: item for item in json.loads(capsys.readouterr().out)}
    assert listed[imported.id]["untrusted_text"] is True
    assert listed[pulled.id]["untrusted_text"] is True
    assert "untrusted_text" not in listed[own.id]

    assert cli.main(["compare", own.id, pulled.id, "--json"]) == 0
    compared = json.loads(capsys.readouterr().out)
    assert compared["untrusted_text"] is True
    assert "ssh://remote-box/store" in compared["untrusted_source"]
    assert "untrusted_text" not in compared["runs"][0]
    assert compared["runs"][1]["untrusted_text"] is True


def test_env_remove_dry_run_in_agent_mode(store, monkeypatch, capsys):
    settings.set_value(
        settings.global_config_path(), "backends.environments.cpu", {"python": sys.executable}
    )
    monkeypatch.setenv("TT_AGENT", "1")
    before = settings.global_config_path().read_bytes()
    assert cli.main(["env", "remove", "cpu", "--dry-run"]) == 0
    assert "Would" in capsys.readouterr().out
    assert settings.global_config_path().read_bytes() == before
    assert cli.main(["env", "remove", "cpu"]) == 8
    assert settings.global_config_path().read_bytes() == before


def test_empty_gc_does_not_require_confirmation(store, monkeypatch):
    monkeypatch.setenv("TT_AGENT", "1")
    assert cli.main(["gc", "--apply"]) == 0


def test_agent_strict_validation_prevents_command_start(store, tmp_path, monkeypatch):
    sentinel = tmp_path / "started"
    command = _script(tmp_path, f"from pathlib import Path\nPath({str(sentinel)!r}).touch()")
    monkeypatch.setattr(backends, "available_backends", lambda: ["cpu"])
    monkeypatch.setattr(backends.get("cuda"), "available", lambda: False)
    monkeypatch.setenv("TT_AGENT", "1")
    with pytest.raises(SystemExit, match="not available"):
        cli.main(["run", "--backend", "cuda", "--quiet", "--", *command])
    assert not sentinel.exists()
    assert not launch_lock_path().exists()
    assert not list_runs()


@pytest.mark.parametrize("failure", ["start", "exit", "callback"])
def test_launch_releases_lock_on_failure(store, tmp_path, monkeypatch, failure):
    from training_tracker.launcher import supervisor

    monkeypatch.setenv("TT_AGENT", "1")
    command = [sys.executable, "-c", "raise SystemExit(3)"]
    if failure == "start":
        command = [str(tmp_path / "missing-interpreter")]
    elif failure == "callback":
        command = [sys.executable, "-c", "import time; time.sleep(30)"]
    processes = []
    original_popen = subprocess.Popen

    def popen(*args, **kwargs):
        assert launch_lock_path().exists()
        child = original_popen(*args, **kwargs)
        processes.append(child)
        return child

    def callback():
        raise RuntimeError("failed handshake")

    monkeypatch.setattr(subprocess, "Popen", popen)
    monkeypatch.setattr(supervisor, "KILL_GRACE_S", 0.01)
    request = supervisor.LaunchRequest(command, backend="rocm", echo=False)
    if failure == "callback":
        request.on_started = callback
        with pytest.raises(RuntimeError, match="failed handshake"):
            supervisor.launch(request)
    else:
        assert supervisor.launch(request).state == "failed"
    assert not launch_lock_path().exists()
    assert all(child.poll() is not None for child in processes)
    with guard.launch_lock("next-run", "rocm"):
        assert launch_lock_path().exists()
    assert not launch_lock_path().exists()


def test_dead_supervisor_with_live_child_keeps_lock(store, monkeypatch):
    from training_tracker._util import atomic_write_json
    from training_tracker.store.layout import RunPaths

    monkeypatch.setenv("TT_AGENT", "1")
    paths = RunPaths(store / "runs" / "orphan-run")
    atomic_write_json(paths.status_json, {"pid": 456, "host": "test-host"})
    atomic_write_json(launch_lock_path(), {"pid": 123, "host": "test-host", "run_id": "orphan-run"})
    monkeypatch.setattr(guard, "pid_alive", lambda pid: False)
    monkeypatch.setattr(guard, "run_process_alive", lambda pid, status: pid == 456)
    with pytest.raises(guard.LaunchLockedError, match="orphan-run"):
        with guard.launch_lock("next-run", "rocm"):
            pytest.fail("the training child still holds the device")
    monkeypatch.setattr(guard, "run_process_alive", lambda *_: False)
    with guard.launch_lock("next-run", "rocm"):
        assert json.loads(launch_lock_path().read_text(encoding="utf-8"))["run_id"] == "next-run"
    assert not launch_lock_path().exists()


def test_competing_stale_takeovers_have_one_winner(store, tmp_path, monkeypatch):
    monkeypatch.setenv("TT_AGENT", "1")
    dead = subprocess.Popen([sys.executable, "-c", "pass"])
    dead.wait(timeout=10)
    launch_lock_path().parent.mkdir(parents=True, exist_ok=True)
    launch_lock_path().write_text(
        json.dumps({"pid": dead.pid, "host": "test-host", "run_id": "dead-run"}),
        encoding="utf-8",
    )
    release = tmp_path / "release"
    contenders = []
    try:
        for index in range(3):
            marker = tmp_path / f"contender-{index}"
            command = _script(
                tmp_path,
                f"""
                import time
                from pathlib import Path
                from training_tracker.launcher.guard import launch_lock, LaunchLockedError
                try:
                    with launch_lock("contender-{index}", "rocm"):
                        Path({str(marker)!r}).write_text("held", encoding="utf-8")
                        deadline = time.monotonic() + 10
                        while not Path({str(release)!r}).exists() and time.monotonic() < deadline:
                            time.sleep(0.01)
                except LaunchLockedError:
                    Path({str(marker)!r}).write_text("refused", encoding="utf-8")
                """,
                name=f"contender-{index}.py",
            )
            contenders.append(subprocess.Popen(command))
        deadline = time.monotonic() + 8
        markers = list(tmp_path.glob("contender-?"))
        while len(markers) < 3 and time.monotonic() < deadline:
            time.sleep(0.01)
            markers = list(tmp_path.glob("contender-?"))
        assert len(markers) == 3
        assert sorted(p.read_text(encoding="utf-8") for p in markers) == [
            "held",
            "refused",
            "refused",
        ]
    finally:
        release.touch()
        for child in contenders:
            child.wait(timeout=15)
    assert not launch_lock_path().exists()


@pytest.mark.parametrize("kind", ["queue", "search", "seeds"])
def test_minutes_budget_stops_active_run_before_next_start(store, tmp_path, monkeypatch, kind):
    from training_tracker.launcher import sweep
    from training_tracker.launcher.supervisor import LaunchRequest, LaunchResult
    from training_tracker.store.control import cancel_stop
    from training_tracker.store.layout import RunPaths

    timers = []

    class Timer:
        def __init__(self, interval, callback, args=()):
            self.interval, self.callback, self.args = interval, callback, args
            self.cancelled = False
            timers.append(self)

        def start(self):
            self.callback(*self.args)

        def cancel(self):
            self.cancelled = True

    monkeypatch.setattr("threading.Timer", Timer)
    starts = []

    def launch(request):
        starts.append(request)
        root = request.resume_dir or store / "runs" / request.run_id
        stop = RunPaths(root).stop_file
        cancel_stop(stop)
        assert request.on_started is not None
        request.on_started()
        assert read_stop(stop) == "step"
        # An epoch allowance expiring later must not weaken the minutes limit.
        for timer in timers:
            timer.callback(*timer.args)
        assert read_stop(stop) == "step"
        return LaunchResult(root.name, root, "stopped", 0)

    request = LaunchRequest(["fake-training"], backend="cpu", echo=False)
    if kind == "queue":
        monkeypatch.setattr(queue_mod, "launch", launch)
        queue_mod.add(request)
        queue_mod.add(request)
        limits = []
        queue_mod.run_worker(max_minutes=1, on_limit=limits.append)
        assert limits == ["max_minutes"]
        assert len(queue_mod.list_jobs({"queued"})) == 1
    elif kind == "search":
        record = sweep.create(
            request,
            tmp_path,
            sweep_id="timed",
            candidates=[{"lr": "1"}, {"lr": "2"}],
            cuts=[1],
            keep=[],
            metric="loss",
            mode="min",
            confirm_seeds=0,
        )
        record["candidates"][0]["run"] = "resumed-run"
        sweep.save(record)
        result = sweep.run("timed", within=120, max_minutes=1, launcher=launch)
        assert result["state"] == "max_minutes"
        assert starts[0].resume_dir is not None
    else:
        with pytest.raises(sweep.BudgetReached, match="--max-minutes"):
            sweep.run_seeds(
                request,
                tmp_path,
                seeds=["0", "1"],
                seed_key="seed",
                group="timed",
                launcher=launch,
                max_minutes=1,
            )
    assert len(starts) == 1
    assert timers and all(timer.cancelled for timer in timers)


def test_dead_supervisor_keeps_uninstrumented_child_protected(store, monkeypatch):
    monkeypatch.setenv("TT_AGENT", "1")
    with guard.launch_lock("plain-command", "rocm"):
        guard.record_launch_child("plain-command", 456)
        info = json.loads(launch_lock_path().read_text(encoding="utf-8"))
        assert info["child_pid"] == 456
        monkeypatch.setattr(guard, "pid_alive", lambda *_: False)
        monkeypatch.setattr(guard, "run_process_alive", lambda pid, status: pid == 456)
        with pytest.raises(guard.LaunchLockedError, match="plain-command"):
            with guard.launch_lock("next-run", "rocm"):
                pytest.fail("the child has not exited")


@pytest.mark.parametrize("agent,backend", [(False, "rocm"), (True, "cpu")])
def test_launch_lock_exemptions_do_not_create_lock_files(store, monkeypatch, agent, backend):
    monkeypatch.setenv("TT_AGENT", "1" if agent else "0")
    monkeypatch.setenv("TT_BACKEND", backend)
    with guard.launch_lock("plain-command", None):
        guard.record_launch_child("plain-command", 456)
        assert not launch_lock_path().exists()
        assert not launch_lock_path().with_suffix(".mutex").exists()


def test_detached_launch_holds_lock_until_child_exits(store, tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("TT_AGENT", "1")
    monkeypatch.setattr(cli, "_can_check_current_backend", lambda *_: False)
    ready, release = tmp_path / "ready", tmp_path / "release"
    command = _script(
        tmp_path,
        f"""
        import time
        from pathlib import Path
        Path({str(ready)!r}).touch()
        deadline = time.monotonic() + 15
        while not Path({str(release)!r}).exists() and time.monotonic() < deadline:
            time.sleep(0.01)
        """,
    )
    try:
        assert cli.main(["run", "--detach", "--backend", "rocm", "--quiet", "--", *command]) == 0
        deadline = time.monotonic() + 10
        while not ready.exists() and time.monotonic() < deadline:
            time.sleep(0.01)
        assert ready.exists()
        info = json.loads(launch_lock_path().read_text(encoding="utf-8"))
        run_id = info["run_id"]
        assert isinstance(info["child_pid"], int)
        with pytest.raises(guard.LaunchLockedError, match=run_id):
            with guard.launch_lock("another-run", "rocm"):
                pytest.fail("detached training is still running")
    finally:
        release.touch()
    assert cli.main(["wait", run_id, "--timeout", "10"]) == 0
    deadline = time.monotonic() + 10
    while launch_lock_path().exists() and time.monotonic() < deadline:
        time.sleep(0.01)
    assert not launch_lock_path().exists()
    capsys.readouterr()


def test_a_hard_kill_needs_yes_in_agent_mode_only(store, tmp_path, monkeypatch, capsys):
    reader = _make_local_run(store, tmp_path, "ended-run")
    capsys.readouterr()

    # Outside agent mode nothing is asked. The run has ended, so there is nothing to kill.
    assert cli.main(["stop", reader.id, "--kill"]) == 0
    capsys.readouterr()

    monkeypatch.setenv("TT_AGENT", "1")
    assert cli.main(["stop", reader.id, "--kill"]) == 8
    err = capsys.readouterr().err
    assert "--yes" in err and "process tree" in err
    assert cli.main(["stop", reader.id, "--kill", "--yes"]) == 0
