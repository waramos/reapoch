"""What a field test on a laptop with no GPU found wrong in the tracker's own output (2026-12-21).

Each case is a figure or a sentence that was wrong or read as a contradiction: the memory of
the wrong process, a step that was not logged, two durations with no name, a count that
denied the line above it, an environment that had not changed, and a repository that was
not there. Runs are written through the SDK or by hand, and nothing reads a real machine.
"""

from __future__ import annotations

import json
import os
import sys
import textwrap
import threading

import pytest

import training_tracker as tt
from training_tracker._util import atomic_write_json
from training_tracker.launcher import cli, supervisor
from training_tracker.launcher.supervisor import LaunchRequest, launch
from training_tracker.probes import Sampler, provenance
from training_tracker.store import RunPaths, RunReader, lineage
from training_tracker.store.compare import compare
from training_tracker.store.diagnose import diagnose
from training_tracker.store.summary import summarize


def _by_hand(store, name, status, *, events=(), steps=(), provenance_json=None):
    """A run as its files, for what the SDK would not write: an end with no last step."""
    paths = RunPaths(store / "runs" / name)
    paths.ensure()
    atomic_write_json(
        paths.run_json,
        {"schema_version": 1, "id": name, "name": name, "project": "demo", "created": 1},
    )
    atomic_write_json(paths.status_json, status)
    if provenance_json is not None:
        atomic_write_json(paths.provenance_json, provenance_json)
    paths.events.write_text("".join(json.dumps(event) + "\n" for event in events), encoding="utf-8")
    paths.scalars.parent.mkdir(exist_ok=True)
    paths.scalars.write_text(
        "".join(json.dumps({"step": s, "t": 1.0 + s, "m": {"loss": 1.0}}) + "\n" for s in steps),
        encoding="utf-8",
    )
    return RunReader(paths.root)


def _cell(table, column):
    """The first run's cell under `column` in the table `tt ls` prints."""
    header, _, row = table.splitlines()[:3]
    return row[header.index(column) :].split()[0]


# --- the memory figure is the training's, not that of the tool that started it ------------------


def test_the_childs_own_id_in_the_status_is_not_taken_for_the_scripts(tmp_path):
    status = tmp_path / "status.json"
    child = 4242
    assert supervisor._script_pid(status, child) is None, "no status yet"
    # What the supervisor writes when it starts the child: under `pixi run` that is pixi.
    atomic_write_json(status, {"pid": child})
    assert supervisor._script_pid(status, child) is None
    atomic_write_json(status, {"pid": os.getpid()})
    assert supervisor._script_pid(status, child) is None
    for crafted in (True, "77", -1, 0, None, 1.5):
        atomic_write_json(status, {"pid": crafted})
        assert supervisor._script_pid(status, child) is None
    # What the SDK writes from inside the training process.
    atomic_write_json(status, {"pid": 5151})
    assert supervisor._script_pid(status, child) == 5151


class _Recording:
    """A probe that keeps the process ids it was asked about."""

    name = "recording"

    def __init__(self):
        self.asked = []

    def available(self):
        return True

    def sample(self, pid):
        self.asked.append(pid)
        return {"proc/rss_mb": 1.0}

    def close(self):
        pass


def test_a_run_started_through_a_wrapper_is_sampled_at_the_script(store, tmp_path, monkeypatch):
    probe = _Recording()

    class Recorded(Sampler):
        def start(self, probes=None):
            super().start(probes=[probe])

    monkeypatch.setattr(supervisor, "Sampler", Recorded)
    script = tmp_path / "train.py"
    script.write_text(
        textwrap.dedent(
            """
            import os, time
            from pathlib import Path
            import training_tracker as tt
            run = tt.init(project="p")
            Path("script.pid").write_text(str(os.getpid()), encoding="utf-8")
            run.log({"loss": 1.0})
            time.sleep(1.5)
            run.finish()
            """
        ),
        encoding="utf-8",
    )
    # As `pixi run` does: a process of its own that waits, then starts the script below it.
    # The wait is longer than two samples, so the wrapper is what the first samples see.
    wrapper = tmp_path / "wrapper.py"
    wrapper.write_text(
        "import subprocess, sys, time\n"
        "time.sleep(1.0)\n"
        "sys.exit(subprocess.call([sys.executable, sys.argv[1]]))\n",
        encoding="utf-8",
    )
    monkeypatch.chdir(tmp_path)
    result = launch(
        LaunchRequest(
            command=[sys.executable, str(wrapper), str(script)], echo=False, telemetry_interval=0.3
        )
    )
    assert result.state == "finished"
    script_pid = int((tmp_path / "script.pid").read_text(encoding="utf-8"))
    assert RunReader(result.run_dir).status()["pid"] == script_pid
    assert script_pid in probe.asked, "the training process was never measured"
    assert probe.asked[0] != script_pid, "the test no longer starts with the wrapper"
    assert probe.asked[-1] == script_pid


# --- the last step is the last one logged --------------------------------------------------------


def test_the_last_step_recorded_is_the_last_one_logged(store, capsys):
    run = tt.init(project="p", name="from-one", argv=[])
    for step in range(1, 6):
        run.log({"loss": 1.0 / step}, step=step)
    run.finish()
    reader = RunReader(run.dir)
    assert reader.status()["last_step"] == 5
    assert summarize(reader)["last_step"] == 5
    assert cli.main(["wait", run.id]) == 0
    assert f"{run.id} finished (last step 5)" in capsys.readouterr().out
    assert cli.main(["ls"]) == 0
    assert _cell(capsys.readouterr().out, "STEP") == "5"


def test_a_run_that_logged_nothing_has_no_last_step(store, capsys):
    run = tt.init(project="p", name="silent", argv=[])
    run.finish()
    assert "last_step" not in RunReader(run.dir).status()
    assert cli.main(["wait", run.id]) == 0
    assert "(no steps)" in capsys.readouterr().out


def test_a_session_that_logs_nothing_keeps_the_last_step_of_the_one_before(store, monkeypatch):
    first = tt.init(project="p", argv=[])
    first.log({"loss": 1.0}, step=7)
    first.finish()
    monkeypatch.setenv("TT_RESUME_FROM", first.id)
    again = tt.init(project="p", argv=[])
    again.finish()
    assert RunReader(first.dir).status()["last_step"] == 7


def test_a_killed_run_is_listed_at_the_last_step_it_logged(store, capsys):
    # As the supervisor leaves a run whose training process was killed: an end and an exit
    # code, and nothing the script's own ending would have written.
    reader = _by_hand(
        store,
        "killed",
        {"state": "failed", "started_at": 1, "ended_at": 9, "exit_code": 1},
        steps=range(0, 601, 100),
    )
    assert summarize(reader)["last_step"] == 600
    assert cli.main(["ls"]) == 0
    assert _cell(capsys.readouterr().out, "STEP") == "600"
    # A step that is not a whole number, as a bundle's can be, is not one.
    crafted = _by_hand(store, "crafted", {"state": "failed"}, steps=[True])
    assert summarize(crafted)["last_step"] is None


# --- two durations, each under its name ----------------------------------------------------------

LAUNCHED = {"state": "finished", "started_at": 100.0, "ended_at": 124.5, "exit_code": 0}
STRETCH = [{"t": 110.0, "type": "run_start"}, {"t": 118.0, "type": "run_end"}]


def test_show_and_diagnose_name_the_wall_time_and_the_scripts_own(store, capsys):
    reader = _by_hand(store, "slow-start", LAUNCHED, events=STRETCH, steps=[1])
    assert cli.main(["show", "slow-start"]) == 0
    assert "ran 24s (trained 8s)" in capsys.readouterr().out
    state = next(f for f in diagnose(reader)["completion"]["facts"] if f["id"] == "state")
    assert state["duration_s"] == 24.5 and state["training_s"] == 8.0
    assert (
        "ran 24.5 s from launch to end (8.0 s of it in the script's own sessions)"
        in (state["text"])
    )
    assert cli.main(["ls"]) == 0
    assert _cell(capsys.readouterr().out, "TRAINED") == "8s"


def test_one_duration_is_shown_once(store, capsys):
    # No stretch was recorded, as for a script that never called the SDK.
    reader = _by_hand(store, "plain", LAUNCHED, steps=[1])
    assert cli.main(["show", "plain"]) == 0
    out = capsys.readouterr().out
    assert "ran 24s\n" in out and "trained" not in out
    state = next(f for f in diagnose(reader)["completion"]["facts"] if f["id"] == "state")
    assert state["training_s"] is None and "from launch to end" not in state["text"]
    # And where the two agree to the second, the second is not repeated.
    _by_hand(
        store,
        "direct",
        LAUNCHED,
        events=[{"t": 100.2, "type": "run_start"}, {"t": 124.4, "type": "run_end"}],
    )
    assert cli.main(["show", "direct"]) == 0
    out = capsys.readouterr().out
    assert "ran 24s\n" in out and "trained" not in out


def test_compare_lists_both_durations(store, capsys):
    _by_hand(store, "slow-start", LAUNCHED, events=STRETCH, steps=[1])
    _by_hand(store, "plain", LAUNCHED, steps=[1])
    assert cli.main(["compare", "slow-start", "plain"]) == 0
    rows = {
        line.split("  ")[0].strip(): line.split()
        for line in capsys.readouterr().out.splitlines()
        if line.startswith(("wall time", "trained"))
    }
    assert rows["wall time"][-2:] == ["24s", "24s"]
    assert rows["trained"][-2:] == ["8s", "-"]


# --- a check that ran in part is counted as one --------------------------------------------------


def test_diagnose_says_when_a_check_it_counts_ran_only_in_part(store, capsys):
    run = tt.init(project="p", name="gap", argv=[])
    run.declare_metric("train/loss", "min", split="train")
    run.declare_metric("val/loss", "min", split="val", primary=True)
    # The usual arrangement: the training loss every few steps, validation at an epoch's end.
    for step, value in ((0, 1.0), (20, 0.6), (40, 0.4)):
        run.log({"train/loss": value}, step=step)
    for step, value in ((25, 0.7), (50, 0.9)):
        run.log({"val/loss": value}, step=step)
    run.finish()
    report = diagnose(RunReader(run.dir))
    skipped = [item for item in report["not_assessed"] if item["check"] == "curves.split_gap"]
    assert skipped and any(f["id"] == "split_gap" for f in report["curves"]["facts"])
    checks = report["checks"]
    # Counted among those that ran, since it gave a fact, and among those that ran in part.
    assert checks["partly"] == 1 and checks["ran"] <= checks["total"]
    assert cli.main(["diagnose", run.id]) == 0
    out = capsys.readouterr().out
    line = f"{checks['ran']} of {checks['total']} checks could run, 1 of them only in part"
    assert line in out


def test_diagnose_adds_nothing_when_every_check_ran_whole(store, capsys):
    run = tt.init(project="p", name="whole", argv=[])
    run.declare_metric("train/loss", "min", split="train")
    run.declare_metric("val/loss", "min", split="val", primary=True)
    for step in range(4):
        run.log({"train/loss": 1.0 / (step + 1), "val/loss": 2.0 / (step + 1)}, step=step)
    run.finish()
    report = diagnose(RunReader(run.dir))
    assert report["checks"]["partly"] == 0
    assert cli.main(["diagnose", run.id]) == 0
    out = capsys.readouterr().out
    assert "checks could run\n" in out and "only in part" not in out


# --- an environment that did not change ----------------------------------------------------------

LOCK = """\
version: 7
environments:
  default:
    channels:
    - url: https://conda.example/forge/
    packages:
      linux-64:
      - conda: https://conda.example/forge/linux-64/numpy-2.0.0-h1_0.conda
  other:
    channels:
    - url: https://conda.example/forge/
    packages:
      linux-64:
      - conda: https://conda.example/forge/linux-64/scipy-1.0.0-h1_0.conda
packages:
- conda: https://conda.example/forge/linux-64/numpy-2.0.0-h1_0.conda
  sha256: 0000
"""


def test_a_lockfiles_entry_for_one_environment_ignores_the_others(tmp_path):
    lock = tmp_path / "pixi.lock"
    lock.write_text(LOCK, encoding="utf-8")
    default, other = (provenance.pixi_lock_part(lock, name) for name in ("default", "other"))
    assert default and other and default != other
    assert provenance.pixi_lock_part(lock, "absent") is None
    assert provenance.pixi_lock_part(lock, "packages") is None, "a top-level key is no environment"
    assert provenance.pixi_lock_part(tmp_path / "none.lock", "default") is None

    # Another environment is changed, and a third is added: this one's entry is as it was.
    changed = LOCK.replace("scipy-1.0.0", "scipy-1.1.0").replace(
        "packages:\n- conda", "  third:\n    channels: []\npackages:\n- conda"
    )
    assert changed != LOCK
    lock.write_text(changed, encoding="utf-8")
    assert provenance.pixi_lock_part(lock, "default") == default
    assert provenance.pixi_lock_part(lock, "other") != other
    # A package of its own changes it. Windows line endings do not.
    lock.write_text(
        LOCK.replace("numpy-2.0.0-h1_0.conda\n  other", "numpy-2.0.1-h1_0.conda\n  other")
    )
    assert provenance.pixi_lock_part(lock, "default") != default
    lock.write_bytes(LOCK.replace("\n", "\r\n").encode("utf-8"))
    assert provenance.pixi_lock_part(lock, "default") == default


def test_a_pixi_environment_records_its_own_entry_of_the_lockfile(tmp_path, monkeypatch):
    (tmp_path / "pixi.lock").write_text(LOCK, encoding="utf-8")
    monkeypatch.setenv("PIXI_ENVIRONMENT_NAME", "default")
    monkeypatch.setenv("PIXI_PROJECT_MANIFEST", str(tmp_path / "pixi.toml"))
    monkeypatch.setattr(provenance.sys, "prefix", str(tmp_path / ".pixi" / "envs" / "default"))
    info = provenance.environment_info()
    assert info["kind"] == "pixi"
    assert info["lock_environment_sha256"] == provenance.pixi_lock_part(
        tmp_path / "pixi.lock", "default"
    )


def _two_runs(store, first, second):
    """Two finished runs whose recorded environments are `first` and `second`."""
    readers = []
    for name, environment in (("one", first), ("two", second)):
        run = tt.init(project="p", name=name, argv=[])
        run.log({"loss": 1.0})
        run.finish()
        reader = RunReader(run.dir)
        recorded = reader.provenance()
        recorded["environment"] = environment
        atomic_write_json(reader.paths.provenance_json, recorded)
        readers.append(reader)
    return readers


def _pixi(fingerprint, **fields):
    return {
        "kind": "pixi",
        "name": "default",
        "python": "3.14.0",
        "freeze_sha256": "f" * 64,
        "fingerprint": fingerprint,
        **fields,
    }


def test_another_environment_in_the_lockfile_is_not_a_change_to_this_one(store, capsys):
    # The lockfile's hash, and with it the fingerprint, changed. The entry of the environment
    # the runs used did not.
    readers = _two_runs(
        store,
        _pixi("aaaaaaaaaaaa", lock_sha256="1" * 64, lock_environment_sha256="e" * 64),
        _pixi("bbbbbbbbbbbb", lock_sha256="2" * 64, lock_environment_sha256="e" * 64),
    )
    result = compare(readers)
    assert "environment" not in result["what_changed"]
    assert not [c for c in result["cautions"] if c["section"] == "environment"]
    assert cli.main(["compare", readers[0].id, "--same", "environment"]) == 0
    assert "1 other run(s) recorded the same environment" in capsys.readouterr().out


def test_a_changed_entry_of_the_lockfile_is_a_change(store):
    readers = _two_runs(
        store,
        _pixi("aaaaaaaaaaaa", lock_sha256="1" * 64, lock_environment_sha256="e" * 64),
        _pixi("bbbbbbbbbbbb", lock_sha256="2" * 64, lock_environment_sha256="d" * 64),
    )
    result = compare(readers)
    assert "environment" in result["what_changed"]
    assert not [c for c in result["cautions"] if c.get("kind") == "lockfile_only"]


def test_runs_from_before_the_entry_was_recorded_differ_with_a_caution(store):
    old = [_pixi("aaaaaaaaaaaa", lock_sha256="1" * 64), _pixi("bbbbbbbbbbbb", lock_sha256="2" * 64)]
    readers = _two_runs(store, *old)
    result = compare(readers)
    assert "environment" in result["what_changed"], "it cannot be shown to be the same"
    said = [c for c in result["cautions"] if c.get("kind") == "lockfile_only"]
    assert [c["run"] for c in said] == [reader.id for reader in readers]
    assert "same list of installed Python packages" in said[0]["text"]

    # The same holds when only one of the runs recorded the entry.
    result = compare(_two_runs(store, old[0], {**old[1], "lock_environment_sha256": "e" * 64}))
    assert "environment" in result["what_changed"]
    assert len([c for c in result["cautions"] if c.get("kind") == "lockfile_only"]) == 2

    # Other packages, or an environment that is not pixi's: no such caution.
    for first, second in (
        (old[0], {**old[1], "freeze_sha256": "0" * 64}),
        ({**old[0], "kind": "venv"}, {**old[1], "kind": "venv"}),
    ):
        result = compare(_two_runs(store, first, second))
        assert "environment" in result["what_changed"]
        assert not [c for c in result["cautions"] if c.get("kind") == "lockfile_only"]


# --- what `tt show` and `tt repro` say where nothing was recorded --------------------------------


@pytest.mark.parametrize(
    ("code", "text"),
    [
        ({"available": False}, "not a git repository"),
        ({"available": True, "commit": None, "dirty": True}, "no commits yet +uncommitted changes"),
        ({"available": True, "commit": None, "dirty": False}, "no commits yet"),
        ({"available": True, "commit": "a" * 40, "dirty": False}, "a" * 12),
        (
            {"available": True, "commit": "a" * 40, "dirty": True},
            "a" * 12 + " +uncommitted changes",
        ),
        ({}, "not recorded"),
        ({"commit": 7}, "7"),
    ],
)
def test_show_says_why_a_run_has_no_commit(code, text):
    assert cli._code_text(code) == text


@pytest.mark.parametrize(
    ("hardware", "text"),
    [
        ({"cpu": "Example CPU", "fingerprint": "abc"}, "Example CPU (no GPU recorded) [abc]"),
        (
            {"gpu": "Example GPU", "gpu_driver": "1.2", "cpu": "Example CPU", "fingerprint": "abc"},
            "Example GPU driver 1.2 [abc]",
        ),
        ({"gpu": "Example GPU", "gpu_driver": None}, "Example GPU"),
        ({}, "not recorded"),
        (
            {"gpu": None, "gpu_driver": None, "cpu": None, "fingerprint": "abc"},
            "not recorded [abc]",
        ),
    ],
)
def test_show_names_the_cpu_where_no_gpu_was_recorded(hardware, text):
    assert cli._hardware_text(hardware) == text
    assert "None" not in cli._hardware_text(hardware)


def test_show_of_a_run_on_a_machine_with_no_gpu_outside_a_repository(store, capsys):
    _by_hand(
        store,
        "laptop",
        {"state": "finished", "started_at": 1, "ended_at": 4},
        provenance_json={
            "code": {"available": False},
            "hardware": {
                "cpu": "Example CPU",
                "gpu": None,
                "gpu_driver": None,
                "fingerprint": "abc",
            },
            "environment": {
                "kind": "venv",
                "name": "env",
                "python": "3.14.0",
                "fingerprint": "def",
            },
        },
    )
    assert cli.main(["show", "laptop"]) == 0
    out = capsys.readouterr().out
    assert "  code         not a git repository\n" in out
    assert "  hardware     Example CPU (no GPU recorded) [abc]\n" in out
    assert "None" not in out and "no commits" not in out


def test_repro_does_not_call_a_tree_clean_where_there_was_no_repository(
    store, tmp_path, monkeypatch, capsys
):
    monkeypatch.chdir(tmp_path)  # the tests' temporary directories are in no repository
    run = tt.init(project="p", name="loose", argv=[])
    run.finish()
    reader = RunReader(run.dir)
    assert reader.provenance()["code"] == {"available": False}
    checks = {c["name"]: c for c in lineage.reproduce(reader, cwd=tmp_path)["checks"]}
    tree = checks["working tree clean"]
    assert (tree["recorded"], tree["status"]) == (None, "unknown")
    assert "outside a git repository" in tree["note"]
    cli.main(["repro", run.id])
    out = capsys.readouterr().out
    assert "working tree clean: the run was started outside a git repository" in out

    # A run in a repository with nothing uncommitted still records a clean tree.
    recorded = reader.provenance()
    recorded["code"] = {"available": True, "commit": "a" * 40, "dirty": False}
    atomic_write_json(reader.paths.provenance_json, recorded)
    checks = {c["name"]: c for c in lineage.reproduce(reader, cwd=tmp_path)["checks"]}
    assert checks["working tree clean"]["recorded"] is True


def test_threads_of_this_file_are_gone():
    """The sampler of the wrapper test is a daemon thread that must have ended with its run."""
    assert not [t for t in threading.enumerate() if t.name == "tt-sampler" and t.is_alive()]
