"""`tt pull`: remote URLs, the remote agent, and applying what it sends.

The end-to-end tests pull from a second store on this machine through the
`local://` transport, which runs the same agent the ssh and colab transports
run, without a shell. Hostile archives are handed to the apply step directly.
"""

from __future__ import annotations

import io
import json
import os
import shlex
import subprocess
import tarfile

import pytest

from training_tracker import settings
from training_tracker.launcher.cli import main
from training_tracker.remote import pull as pull_mod
from training_tracker.remote.pull import PullError, follow, pull_once
from training_tracker.remote.transport import BOOTSTRAP, parse_url, remote_command
from training_tracker.store import RunReader
from training_tracker.store.compare import summarize

RUN = "20261116-090000-abcd"


# --- URLs and commands ----------------------------------------------------------


def test_urls_parse_into_remotes():
    lab = parse_url("ssh://me@lab-box:2222/~/.training-tracker?python=python3.12", name="lab")
    assert (lab.kind, lab.user, lab.host, lab.port, lab.store, lab.python) == (
        "ssh", "me", "lab-box", 2222, "~/.training-tracker", "python3.12",
    )  # fmt: skip
    colab = parse_url("colab://reapoch-check/content/reapoch_check/work/tt_home")
    assert (colab.kind, colab.session, colab.store) == (
        "colab", "reapoch-check", "/content/reapoch_check/work/tt_home",
    )  # fmt: skip
    assert parse_url("local:///srv/store").store == "/srv/store"


@pytest.mark.parametrize(
    "url",
    [
        "ssh://-oProxyCommand=evil/p",  # an option, not a host
        "colab://-x/p",
        # A URL with a password in it.
        "ssh://me:secret@host/p",  # pragma: allowlist secret
        "ssh://host:99999/p",
        "ssh://host/p?python=py;rm",
        "ssh://host/p?shell=1",
        "http://host/p",
        "ssh://host",  # no store path
    ],
)
def test_unusable_urls_are_refused(url):
    with pytest.raises(ValueError):
        parse_url(url)


@pytest.mark.parametrize(
    "argv",
    [["python3", "-c", BOOTSTRAP], ["a b", "it's", '"q"', "$HOME", "`id`", "x\ny", ";", "*"]],
)
def test_remote_command_quotes_every_argument(argv):
    assert shlex.split(remote_command(argv)) == argv


def test_commands_keep_ssh_options_away_from_the_destination():
    ssh = parse_url("ssh://me@lab/~/s").command()
    assert ssh[:3] == ["ssh", "-o", "BatchMode=yes"]
    assert ssh[ssh.index("--") + 1] == "me@lab" and len(ssh) == ssh.index("--") + 3
    assert shlex.split(ssh[-1]) == ["python3", "-c", BOOTSTRAP]
    colab = parse_url("colab://sess/content/s").command()
    assert colab[:5] == ["colab", "ssh", "-s", "sess", "--"] and len(colab) == 6


# --- end to end through the local transport -------------------------------------


def write_run(store, run=RUN, steps=3):
    root = store / "runs" / run
    (root / "metrics").mkdir(parents=True, exist_ok=True)
    (root / "control").mkdir(exist_ok=True)
    (root / "checkpoints").mkdir(exist_ok=True)
    (root / "run.json").write_text(json.dumps({"id": run, "name": "far", "project": "p"}))
    (root / "status.json").write_text(
        json.dumps({"state": "running", "pid": 4242, "host": "colab-vm", "started_at": 1.0})
    )
    (root / "launch.json").write_text(
        json.dumps({"command": ["python", "evil.py"], "cwd": "/content", "environment": {}})
    )
    with open(root / "metrics" / "scalars.jsonl", "a", encoding="utf-8", newline="\n") as handle:
        for step in range(steps):
            handle.write(
                json.dumps({"step": step, "t": 1.0, "m": {"loss": 1.0 / (step + 1)}}) + "\n"
            )
    (root / "control" / "stop").write_text("step")
    (root / "checkpoints" / "step-1.pt").write_bytes(b"weights")
    (root / "checkpoints" / "manifest.jsonl").write_text('{"step": 1}\n')
    os.symlink("/etc/passwd", root / "link.txt")
    return root


@pytest.fixture
def stores(tmp_path):
    far, here = tmp_path / "far", tmp_path / "here"
    far.mkdir()
    return far, here, parse_url(f"local://{far}", name="lab")


def test_a_pull_copies_runs_and_marks_them(stores):
    far, here, remote = stores
    write_run(far)
    changed = pull_once(remote, home=here)
    assert list(changed) == [RUN]
    local = here / "runs" / RUN
    assert (local / "metrics" / "scalars.jsonl").read_text().count("\n") == 3
    assert (local / "checkpoints" / "manifest.jsonl").exists()
    for absent in ("control", "checkpoints/step-1.pt", "link.txt"):
        assert not (local / absent).exists(), absent
    status = json.loads((local / "status.json").read_text())
    assert "pid" not in status and "host" not in status and status["state"] == "running"
    launch = json.loads((local / "launch.json").read_text())
    assert launch["imported"] is True and launch["pulled_from"] == "lab"
    assert "cwd" not in launch and "command" not in launch
    assert launch["recorded_command"] == ["python", "evil.py"]
    reader = RunReader(local)
    assert reader.is_imported() and summarize(reader)["remote"] == "lab"


def test_a_second_pull_sends_only_what_is_new(stores):
    far, here, remote = stores
    root = write_run(far)
    pull_once(remote, home=here)
    assert pull_once(remote, home=here) == {}
    line = json.dumps({"step": 3, "t": 2.0, "m": {"loss": 0.2}}) + "\n"
    with open(root / "metrics" / "scalars.jsonl", "a", encoding="utf-8", newline="\n") as handle:
        handle.write(line)
    changed = pull_once(remote, home=here)
    assert changed == {RUN: {"files": 1, "bytes": len(line)}}  # the tail, not the file
    assert (here / "runs" / RUN / "metrics" / "scalars.jsonl").read_text().count("\n") == 4


def test_checkpoints_come_only_when_asked(stores):
    far, here, remote = stores
    write_run(far)
    pull_once(remote, home=here, checkpoints=True)
    assert (here / "runs" / RUN / "checkpoints" / "step-1.pt").read_bytes() == b"weights"


def test_a_pull_reports_the_checkpoints_it_left_behind(stores):
    far, here, remote = stores
    write_run(far)
    (far / "runs" / RUN / "checkpoints" / "step-2.pt").write_bytes(b"more")
    left = {}
    pull_once(remote, home=here, left_behind=left)
    assert left == {"files": 2, "bytes": 11}
    pull_once(remote, home=here, checkpoints=True, left_behind=left)
    assert left == {}
    pull_once(remote, home=here, left_behind=left)
    assert left == {}, "copied files are not left behind"


def test_an_agent_that_was_not_asked_sends_no_report(stores):
    far, _, remote = stores
    write_run(far)
    request = {"store": str(far), "known": {}, "agent_bytes": len(pull_mod.AGENT_SOURCE.encode())}
    stdin = (json.dumps(request) + "\n").encode() + pull_mod.AGENT_SOURCE.encode()
    out = subprocess.run(remote.command(), input=stdin, capture_output=True, check=True).stdout
    with tarfile.open(fileobj=io.BytesIO(out)) as tar:
        assert all(m.name.startswith(RUN + "/") for m in tar)


def test_a_result_without_the_report_leaves_the_count_empty(stores):
    _, here, remote = stores
    left = {"files": 9, "bytes": 9}
    pull_once(remote, home=here, run_command=answering(archive()), left_behind=left)
    assert left == {}


def test_pull_prints_one_line_about_checkpoints_left_behind(store, tmp_path, capsys):
    far = tmp_path / "far"
    write_run(far)
    url = f"local://{far}"
    assert main(["pull", url]) == 0
    out = capsys.readouterr().out
    assert out.count("tt pull --checkpoints") == 1
    assert "1 checkpoint file(s) (7 B)" in out
    assert main(["pull", url, "--checkpoints"]) == 0
    assert "tt pull --checkpoints" not in capsys.readouterr().out
    assert main(["pull", url]) == 0
    assert "tt pull --checkpoints" not in capsys.readouterr().out


def test_following_says_it_once_per_change_and_at_the_end(store, tmp_path, capsys, monkeypatch):
    far = tmp_path / "far"
    write_run(far)
    ticks = iter([False, False, False, True])
    monkeypatch.setattr("training_tracker.launcher.remote_cli.time.sleep", lambda _: None)
    monkeypatch.setattr("training_tracker.launcher.remote_cli.signal.signal", lambda *a: None)
    real_follow = follow

    def quick(remote, report, interval, stop, **kwargs):
        return real_follow(remote, report, interval=0, stop=lambda: next(ticks), **kwargs)

    monkeypatch.setattr("training_tracker.launcher.remote_cli.follow", quick)
    assert main(["pull", f"local://{far}", "--follow"]) == 0
    assert capsys.readouterr().out.count("tt pull --checkpoints") == 2


@pytest.mark.parametrize(
    "body", [b'{"files": Infinity, "bytes": 1}', b'{"files": 1e400, "bytes": 1}']
)
def test_a_hostile_count_is_ignored(stores, body):
    _, here, remote = stores
    left = {}
    members = [("tt-checkpoints-left", body, tarfile.REGTYPE, {})]
    pull_once(remote, home=here, run_command=answering(archive(*members)), left_behind=left)
    assert left == {}


def test_a_failed_pull_keeps_the_last_good_count(stores):
    far, here, remote = stores
    write_run(far)
    left = {}
    pull_once(remote, home=here, left_behind=left)
    assert left["files"] == 1
    with pytest.raises(PullError):
        pull_once(remote, home=here, run_command=answering(b"", returncode=1), left_behind=left)
    assert left["files"] == 1


def test_checkpoints_too_big_to_copy_are_counted_even_when_asked_for(stores, monkeypatch):
    far, here, remote = stores
    write_run(far)
    (far / "runs" / RUN / "checkpoints" / "huge.pt").write_bytes(b"x" * 2000)
    monkeypatch.setattr(pull_mod, "MAX_FILE_BYTES", 1000)
    left = {}
    pull_once(remote, home=here, checkpoints=True, left_behind=left)
    assert left == {"too_big": 1}
    pull_once(remote, home=here, left_behind=left)
    assert left == {"too_big": 1}, "the copied file is not left, the huge one still is"


def test_a_follow_that_ends_on_a_failed_pull_still_says_it(store, tmp_path, capsys, monkeypatch):
    far = tmp_path / "far"
    write_run(far)
    ticks = iter([False, False, False, True])
    real_pull = pull_mod.pull_once
    calls = []

    def flaky(remote, **kwargs):
        calls.append(1)
        if len(calls) > 1:
            kwargs["run_command"] = answering(b"", returncode=1)
        return real_pull(remote, **kwargs)

    monkeypatch.setattr(pull_mod, "pull_once", flaky)
    monkeypatch.setattr("training_tracker.launcher.remote_cli.time.sleep", lambda _: None)
    monkeypatch.setattr("training_tracker.launcher.remote_cli.signal.signal", lambda *a: None)
    real_follow = follow

    def quick(remote, report, interval, stop, **kwargs):
        return real_follow(remote, report, interval=0, stop=lambda: next(ticks), **kwargs)

    monkeypatch.setattr("training_tracker.launcher.remote_cli.follow", quick)
    main(["pull", f"local://{far}", "--follow"])
    assert capsys.readouterr().out.count("tt pull --checkpoints") == 2


def test_a_local_run_with_the_same_id_is_never_overwritten(stores):
    far, here, remote = stores
    write_run(far)
    mine = here / "runs" / RUN
    mine.mkdir(parents=True)
    (mine / "run.json").write_text('{"name": "mine"}')
    assert pull_once(remote, home=here) == {}
    assert json.loads((mine / "run.json").read_text()) == {"name": "mine"}


def test_a_pulled_run_deleted_here_is_not_pulled_again(stores):
    import shutil

    far, here, remote = stores
    write_run(far)
    pull_once(remote, home=here)
    shutil.rmtree(here / "runs" / RUN)
    assert pull_once(remote, home=here) == {}
    assert not (here / "runs" / RUN).exists()


def test_a_local_file_out_of_step_is_sent_whole_next_time(stores):
    far, here, remote = stores
    root = write_run(far)
    pull_once(remote, home=here)
    local = here / "runs" / RUN / "metrics" / "scalars.jsonl"
    local.write_text("edited here\n")
    with open(root / "metrics" / "scalars.jsonl", "a", encoding="utf-8", newline="\n") as handle:
        handle.write('{"step": 9}\n')
    assert pull_once(remote, home=here) == {}  # the tail is refused
    assert local.read_text() == "edited here\n"
    pull_once(remote, home=here)
    assert local.read_text() == (root / "metrics" / "scalars.jsonl").read_text()


# --- what comes back is untrusted -----------------------------------------------


def archive(*members):
    buffer = io.BytesIO()
    with tarfile.open(fileobj=buffer, mode="w", format=tarfile.PAX_FORMAT) as tar:
        for name, data, kind, headers in members:
            info = tarfile.TarInfo(name)
            info.type = kind
            info.size = len(data) if kind == tarfile.REGTYPE else 0
            if kind == tarfile.SYMTYPE:
                info.linkname = "/etc/passwd"
            info.pax_headers = headers or {
                "tt.offset": "0", "tt.size": str(len(data)), "tt.mtime_ns": "1",
            }  # fmt: skip
            tar.addfile(info, io.BytesIO(data) if kind == tarfile.REGTYPE else None)
    return buffer.getvalue()


def answering(payload, returncode=0, stderr=b""):
    def run(argv, **kwargs):
        assert kwargs["input"].startswith(b"{")
        return subprocess.CompletedProcess(argv, returncode, payload, stderr)

    return run


@pytest.mark.parametrize(
    "member",
    [
        (f"{RUN}/../../escape.txt", b"x", tarfile.REGTYPE, None),
        (f"{RUN}/link", b"", tarfile.SYMTYPE, None),
        ("not-a-run/run.json", b"{}", tarfile.REGTYPE, None),
        (f"{RUN}/control/stop", b"step", tarfile.REGTYPE, None),
        (f"{RUN}/.git/config", b"x", tarfile.REGTYPE, None),
        (f"{RUN}/a\\b", b"x", tarfile.REGTYPE, None),
        (f"{RUN}/run.json", b"{}", tarfile.REGTYPE, {"tt.offset": "5", "tt.size": "2"}),
        (
            f"{RUN}/run.json",
            b"{}",
            tarfile.REGTYPE,
            {"tt.offset": "0", "tt.size": "9", "tt.mtime_ns": "1"},
        ),  # fmt: skip
    ],
)
def test_hostile_members_are_refused(stores, member):
    _, here, remote = stores
    with pytest.raises(PullError, match="refused"):
        pull_once(remote, home=here, run_command=answering(archive(member)))
    assert not (here.parent / "escape.txt").exists()
    assert not any((here / "runs").rglob("link"))


def test_a_failing_remote_says_why(stores):
    _, here, remote = stores
    with pytest.raises(PullError, match="exit code 255: ssh: connect refused"):
        pull_once(remote, home=here, run_command=answering(b"", 255, b"ssh: connect refused\n"))
    with pytest.raises(PullError, match="unreadable archive"):
        pull_once(remote, home=here, run_command=answering(b"not a tar"))


def test_follow_stops_when_asked_and_after_repeated_failures(stores):
    _, here, remote = stores
    seen = []
    stops = iter([False, False, True])
    assert follow(remote, lambda c, e: seen.append((c, e)), interval=0, home=here,
                  stop=lambda: next(stops)) == 0  # fmt: skip
    assert seen and all(error is None for _, error in seen)
    failing = answering(b"", 1, b"gone\n")
    errors = []
    assert follow(remote, lambda c, e: errors.append(e), interval=0, max_failures=3,
                  home=here, run_command=failing) == 1  # fmt: skip
    assert len(errors) == 3 and all("gone" in e for e in errors)


# --- settings and the command line ----------------------------------------------


def test_remotes_are_machine_settings():
    assert settings.is_machine_key("remotes.lab")
    assert settings.validate_value("remotes.lab", "colab://s/content/x")[1] is None
    assert "must be a remote URL" in settings.validate_value("remotes.lab", "ssh://-o/x")[1]


def test_remote_add_ls_rm_and_pull_by_name(store, tmp_path, capsys, monkeypatch):
    far = tmp_path / "far"
    write_run(far)
    monkeypatch.chdir(tmp_path)  # outside any project: settings go to the global file
    assert main(["remote", "add", "lab", f"local://{far}"]) == 0
    assert main(["pull", "lab"]) == 0
    assert RUN in capsys.readouterr().out
    assert main(["remote", "ls"]) == 0
    listing = capsys.readouterr().out
    assert "lab" in listing and " 1 " in listing
    assert main(["ls"]) == 0
    assert "far @lab" in capsys.readouterr().out
    assert main(["remote", "rm", "lab"]) == 0
    assert (store / "runs" / RUN).exists(), "pulled runs stay"
    with pytest.raises(SystemExit, match="no remote named 'lab'"):
        main(["pull", "lab"])


def test_the_agent_source_is_what_the_bootstrap_runs():
    assert "def main(request)" in pull_mod.AGENT_SOURCE
    assert "exec(compile(" in BOOTSTRAP and "agent_bytes" in BOOTSTRAP


def test_an_identity_file_is_passed_as_a_key_never_as_an_option():
    colab = parse_url("colab://s/content/x?identity=/home/me/.ssh/colab%20key").command()
    assert colab[colab.index("-i") + 1] == "/home/me/.ssh/colab key"
    ssh = parse_url("ssh://h/~/s?identity=/k").command()
    assert ssh[ssh.index("-i") + 1] == "/k" and ssh.index("-i") < ssh.index("--")
    with pytest.raises(ValueError):
        parse_url("colab://s/x?identity=-oProxyCommand=evil")
