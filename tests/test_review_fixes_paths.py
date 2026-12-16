"""More defects a review reproduced: local paths that stayed in records, and code read too late."""

from __future__ import annotations

import json
import shutil
import subprocess
import sys
import zipfile
from pathlib import Path, PureWindowsPath

import pytest

from training_tracker import settings
from training_tracker.launcher import queue
from training_tracker.launcher.cli import main
from training_tracker.launcher.envspec import EnvSpec
from training_tracker.launcher.supervisor import LaunchRequest
from training_tracker.store import list_runs
from training_tracker.store.bundle import export_run
from training_tracker.store.shareable import shareable_text, without_paths

GIT = shutil.which("git")
BS = chr(92)


def write(path: Path, text: str) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(text.encode("utf-8"))
    return path


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("cannot open D:/data/private-project/train.csv", "cannot open train.csv"),
        (f"No such file: 'C:{BS}Users{BS}someone{BS}runs{BS}x.pt'", "No such file: 'x.pt'"),
        (
            "failed in /home/someone/work/train.py, see /tmp/log.txt",
            "failed in train.py, see log.txt",
        ),
        ("~/data/mnist is missing", "mnist is missing"),
        (f"{BS}{BS}server{BS}share{BS}sets{BS}x is offline", "x is offline"),
        # Slashes that are not paths stay as they are.
        ("val/loss rose; 1/2; and/or; https://example.org/a/b; 2026/11/14; ./data/x; a / b", None),
        ("shape (3, 4) / (5, 6)", None),
        ("", None),
    ],
)
def test_paths_in_running_text_are_cut_to_their_last_part(text, expected):
    assert shareable_text(text) == (text if expected is None else expected)
    assert shareable_text(7) == 7 and shareable_text(None) is None


def test_without_paths_reaches_every_string_and_nothing_else():
    value = {
        "data": "D:/sets/mnist",
        "lr": 0.1,
        "metric": "val/loss",
        "more": ["/srv/x/y.pt", 3, None],
    }
    assert without_paths(value) == {
        "data": "mnist",
        "lr": 0.1,
        "metric": "val/loss",
        "more": ["y.pt", 3, None],
    }


def test_without_paths_cuts_path_objects_tuples_and_paths_with_spaces():
    value = {
        "root": PureWindowsPath("C:/Users/Jane Doe/secret/mnist"),
        "pair": ("/srv/a b/x.pt", 2),
        "text": "C:\\Users\\Jane Doe\\secret\\mnist",
        "note": "read from /srv/sets/mnist today",
    }
    assert without_paths(value) == {
        "root": "mnist",
        "pair": ["x.pt", 2],
        "text": "mnist",
        "note": "read from mnist today",
    }


FAILING = (
    "import sys\nimport training_tracker as tt\n"
    "run = tt.init(project='p', config={'data': ''})\n"
    "raise FileNotFoundError('cannot open ' + sys.argv[1].split('=', 1)[1] + '/train.csv')\n"
)


def _launch_script(tmp_path, monkeypatch, body, *arguments):
    script = write(tmp_path / "work" / "train.py", body)
    monkeypatch.chdir(script.parent)
    code = main(["run", "--quiet", "--", sys.executable, str(script), *arguments])
    (reader,) = list_runs()
    return code, reader


def _every_text(root: Path) -> str:
    return "\n".join(
        path.read_text(encoding="utf-8", errors="replace")
        for path in sorted(root.rglob("*"))
        if path.is_file() and path.suffix in {".json", ".jsonl", ".log", ".txt"}
    )


def test_without_host_details_no_typed_path_stays_in_the_run(store, tmp_path, monkeypatch):
    write(settings.global_config_path(), "[capture]\nhost_details = false\n")
    settings._forget()
    private = tmp_path / "private-datasets" / "trial-7"
    private.mkdir(parents=True)
    code, reader = _launch_script(tmp_path, monkeypatch, FAILING, f"data={private.as_posix()}")
    assert code != 0 and reader.state() == "failed"
    text = _every_text(reader.paths.root)
    assert "private-datasets" not in text, "a path typed on the command line stayed in the run"
    assert reader.config()["data"] == "trial-7"
    assert reader.status()["failure"]["message"] == "cannot open train.csv"


def test_a_default_export_cuts_typed_paths_that_the_run_recorded(store, tmp_path, monkeypatch):
    private = tmp_path / "private-datasets" / "trial-7"
    private.mkdir(parents=True)
    code, reader = _launch_script(tmp_path, monkeypatch, FAILING, f"data={private.as_posix()}")
    assert code != 0
    assert "private-datasets" in _every_text(reader.paths.root)  # recorded in full locally

    bundle = export_run(reader, tmp_path / "out.ttrun.zip")
    with zipfile.ZipFile(bundle) as archive:
        members = {n: archive.read(n).decode("utf-8", "replace") for n in archive.namelist()}
    assert "private-datasets" not in "\n".join(members.values())
    assert json.loads(members["run/config.json"])["data"] == "trial-7"
    assert json.loads(members["run/status.json"])["failure"]["message"] == "cannot open train.csv"
    overrides = json.loads(members["run/provenance.json"])["config_sources"]["overrides"]
    assert overrides == {"data": "trial-7"}


def _git(cwd, *args):
    command = [GIT, "-c", "user.name=t", "-c", "user.email=t@example.invalid", *args]
    return subprocess.run(command, cwd=cwd, capture_output=True, text=True)


@pytest.mark.skipif(GIT is None, reason="needs git")
def test_the_code_of_an_uninstrumented_run_is_read_when_it_starts(store, tmp_path, monkeypatch):
    repo = tmp_path / "work"
    repo.mkdir()
    _git(repo, "init", "-q")
    write(repo / "notes.txt", "before\n")
    body = "from pathlib import Path\nPath('notes.txt').write_text('edited during the run')\n"
    write(repo / "train.py", body)
    _git(repo, "add", ".")
    _git(repo, "commit", "-q", "-m", "start")
    commit = _git(repo, "rev-parse", "HEAD").stdout.strip()

    code, reader = _launch_script(tmp_path, monkeypatch, body)
    assert code == 0 and (repo / "notes.txt").read_text() == "edited during the run"
    recorded = reader.provenance()["code"]
    assert recorded["commit"] == commit
    assert recorded["dirty"] is False, "an edit made while the run was going became its code"
    assert not (reader.paths.artifacts_dir / "dirty.patch").exists()


def test_a_finished_queue_job_holds_no_paths_without_host_details(store, tmp_path):
    write(settings.global_config_path(), "[capture]\nhost_details = false\n")
    settings._forget()
    request = LaunchRequest(
        command=["python", str(tmp_path / "private" / "train.py"), f"data={tmp_path / 'sets'}"],
        env_spec=EnvSpec("venv", path=str(tmp_path / "envs" / "torch")),
    )
    job = queue.add(request, cwd=tmp_path / "private")
    assert "cwd" in queue.get(job["id"])  # a waiting job keeps what the worker needs

    job["state"] = "done"
    queue._save(job)
    stored = queue.get(job["id"])
    assert tmp_path.name not in json.dumps(stored) and "cwd" not in stored
    assert stored["request"]["command"] == ["python", "train.py", "data=sets"]
    assert stored["request"]["environment"] == {"kind": "venv"}
