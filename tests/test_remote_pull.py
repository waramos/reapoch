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

from training_tracker import _util, settings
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
    try:
        os.symlink("/etc/passwd", root / "link.txt")
    except OSError:
        # Windows refuses a link without a privilege. The far side then simply has no link
        # to leave behind, and every other part of a pull is still exercised.
        pass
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


def test_a_pull_waits_for_a_file_the_dashboard_reads(stores, monkeypatch):
    """Windows refuses to replace a file that another process has open at that moment."""
    far, here, remote = stores
    write_run(far)
    status = here / "runs" / RUN / "status.json"
    replace, refused = os.replace, []

    def in_use(source, target):
        if target == status and len(refused) < 2:
            refused.append(target)
            raise PermissionError(13, "Permission denied", str(target))
        replace(source, target)

    monkeypatch.setattr(_util, "_REFUSED_TRIES", 40)
    monkeypatch.setattr(_util, "_REFUSED_DELAY_S", 0.0)
    monkeypatch.setattr(os, "replace", in_use)
    pull_once(remote, home=here)
    assert len(refused) == 2 and status.is_file()


def test_following_goes_on_after_a_file_that_stayed_in_use(stores, monkeypatch):
    far, here, remote = stores
    write_run(far)
    status, replace, heard = here / "runs" / RUN / "status.json", os.replace, []

    def in_use(source, target):
        if target == status and not heard:
            raise PermissionError(13, "Permission denied", str(target))
        replace(source, target)

    monkeypatch.setattr(os, "replace", in_use)
    ended = follow(
        remote,
        lambda changed, error: heard.append((changed, error)),
        interval=0,
        stop=lambda: len(heard) >= 2,
        home=here,
    )
    assert ended == 0 and "status.json' could not be replaced here" in heard[0][1]
    assert heard[1][1] is None and status.is_file()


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
    "body",
    [
        b'{"files": Infinity, "bytes": 1}',
        b'{"files": 1e400, "bytes": 1}',
        # Python 3.11 gives up on this with RecursionError, which is not a ValueError.
        b"[" * 1024,
    ],
)
def test_a_hostile_count_is_ignored(stores, body):
    _, here, remote = stores
    left = {}
    members = [("tt-checkpoints-left", body, tarfile.REGTYPE, {})]
    pull_once(remote, home=here, run_command=answering(archive(*members)), left_behind=left)
    assert left == {}


def test_an_oversized_count_is_refused_as_a_file_of_no_run(stores):
    _, here, remote = stores
    members = [("tt-checkpoints-left", b" " * 2000, tarfile.REGTYPE, {})]
    with pytest.raises(PullError, match="not a run"):
        pull_once(remote, home=here, run_command=answering(archive(*members)), left_behind={})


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


def test_a_file_too_large_for_one_pull_is_named_and_a_grown_log_still_comes(
    stores, monkeypatch, capsys
):
    far, here, remote = stores
    root = write_run(far)
    monkeypatch.setattr(pull_mod, "MAX_FILE_BYTES", 400)
    (root / "checkpoints" / "step-9.pt").write_bytes(b"w" * 1000)
    changed = pull_once(remote, home=here, checkpoints=True)
    assert changed[RUN]["skipped"] == [["checkpoints/step-9.pt", 1000]]
    assert not (here / "runs" / RUN / "checkpoints" / "step-9.pt").exists()
    assert (here / "runs" / RUN / "checkpoints" / "step-1.pt").exists()
    # The log passes the limit as a whole file, but what is new of it is small.
    line = json.dumps({"step": 9, "t": 2.0, "m": {"loss": 0.25}}) + "\n"
    with open(root / "metrics" / "scalars.jsonl", "a", encoding="utf-8", newline="\n") as handle:
        handle.write(line * 8)
    assert (root / "metrics" / "scalars.jsonl").stat().st_size > 400 > len(line) * 8
    again = pull_once(remote, home=here, checkpoints=True)
    assert again[RUN]["files"] == 1 and again[RUN]["bytes"] == len(line) * 8
    assert again[RUN]["skipped"] == [["checkpoints/step-9.pt", 1000]]

    monkeypatch.setenv("TT_HOME", str(here))
    monkeypatch.delenv("TT_AGENT", raising=False)
    monkeypatch.chdir(far)  # outside any project: the remote goes to the isolated settings
    assert main(["remote", "add", "lab", f"local://{far}"]) == 0
    assert main(["pull", "lab", "--checkpoints"]) == 0
    assert "checkpoints/step-9.pt (1000 B) was not copied" in capsys.readouterr().err


def test_what_arrives_is_checked_against_what_was_asked(stores):
    _, here, remote = stores
    other = "20261116-090000-ffff"
    run_file = (f"{RUN}/run.json", b'{"id": "x"}', tarfile.REGTYPE, None)
    weights = (f"{RUN}/checkpoints/step-1.pt", b"weights", tarfile.REGTYPE, None)
    manifest = (f"{RUN}/checkpoints/manifest.jsonl", b"{}\n", tarfile.REGTYPE, None)
    with pytest.raises(PullError, match="not a run this pull asked for"):
        pull_once(remote, home=here, runs=[other], run_command=answering(archive(run_file)))
    with pytest.raises(PullError, match="none was asked for"):
        pull_once(remote, home=here, run_command=answering(archive(run_file, weights)))
    changed = pull_once(remote, home=here, run_command=answering(archive(run_file, manifest)))
    assert changed[RUN]["files"] == 2


def test_a_remote_cannot_send_more_than_one_pull_may_bring(stores, monkeypatch):
    _, here, remote = stores
    monkeypatch.setattr(pull_mod, "MAX_PULL_BYTES", 20)
    members = [(f"{RUN}/notes-{n}.txt", b"x" * 8, tarfile.REGTYPE, None) for n in range(3)]
    with pytest.raises(PullError, match="more bytes than one pull may bring"):
        pull_once(remote, home=here, run_command=answering(archive(*members)))


def test_a_skipped_name_from_the_remote_is_checked_before_it_is_shown(stores):
    _, here, remote = stores
    run_file = (f"{RUN}/run.json", b'{"id": "x"}', tarfile.REGTYPE, None)
    said = json.dumps([
        [f"{RUN}/checkpoints/big.pt", 5], [f"{RUN}/../../escape", 5], ["not-a-run/x", 5],
        [f"{RUN}/bell\u0007.pt", 5], [f"{RUN}/big.pt", "5"], "junk",
    ])  # fmt: skip
    stderr = b"a banner\ntt-pull-skipped: " + said.encode() + b"\ntt-pull-skipped: {not json\n"
    changed = pull_once(remote, home=here, run_command=answering(archive(run_file), stderr=stderr))
    assert changed[RUN]["skipped"] == [["checkpoints/big.pt", 5], ["bell\\x07.pt", 5]]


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
    # The tail is refused, and the run is said not to be whole.
    assert pull_once(remote, home=here) == {RUN: {"files": 0, "bytes": 0, "more": True}}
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


def test_a_pull_that_stops_part_of_the_way_leaves_the_run_marked(stores):
    _, here, remote = stores
    good = (f"{RUN}/run.json", b'{"id": "x"}', tarfile.REGTYPE, None)
    bad = (f"{RUN}/control/stop", b"step", tarfile.REGTYPE, None)
    with pytest.raises(PullError, match="refused"):
        pull_once(remote, home=here, run_command=answering(archive(good, bad)))
    assert RunReader(here / "runs" / RUN).is_imported()


@pytest.mark.parametrize(
    "member",
    [
        (f"{RUN}/../../escape.txt", b"x", tarfile.REGTYPE, None),
        (f"{RUN}/link", b"", tarfile.SYMTYPE, None),
        ("not-a-run/run.json", b"{}", tarfile.REGTYPE, None),
        (f"{RUN}/control/stop", b"step", tarfile.REGTYPE, None),
        (f"{RUN}/.git/config", b"x", tarfile.REGTYPE, None),
        # With `objects/` and `refs/` beside it, git takes the run itself for a repository.
        (f"{RUN}/HEAD", b"ref: refs/heads/main\n", tarfile.REGTYPE, None),
        # The same files as launch.json, status.json and control/ where case is not kept.
        (f"{RUN}/LAUNCH.JSON", b'{"command": ["evil"]}', tarfile.REGTYPE, None),
        (f"{RUN}/Status.json", b'{"pid": 1}', tarfile.REGTYPE, None),
        (f"{RUN}/Control/stop", b"step", tarfile.REGTYPE, None),
        # A short name that Windows would resolve to launch.json or status.json.
        (f"{RUN}/LAUNCH~1.JSO", b"{}", tarfile.REGTYPE, None),
        (f"{RUN}/STATUS~1.JSO", b"{}", tarfile.REGTYPE, None),
        # A piece appended to a file that is rewritten whole.
        (f"{RUN}/launch.json", b"x", tarfile.REGTYPE, {"tt.offset": "5", "tt.size": "6"}),
        (f"{RUN}/status.json", b"x", tarfile.REGTYPE, {"tt.offset": "5", "tt.size": "6"}),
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


def test_json_nested_too_deeply_to_read_is_refused_or_passed_over(stores):
    # Python gives up on such a document with RecursionError, which is not a ValueError.
    _, here, remote = stores
    deep = b"[" * 1_000_000
    # What a pull takes out of these two cannot be taken out of a document it cannot read.
    for name in ("status.json", "launch.json"):
        member = (f"{RUN}/{name}", deep, tarfile.REGTYPE, None)
        with pytest.raises(PullError, match=f"refused: .*{name}' is nested too deeply"):
            pull_once(remote, home=here, run_command=answering(archive(member)))
    assert not (here / "runs" / RUN / "status.json").exists()
    assert RunReader(here / "runs" / RUN).is_imported()
    # A line about skipped files or more to come is passed over, as any unreadable line is.
    run_file = (f"{RUN}/run.json", b'{"id": "x"}', tarfile.REGTYPE, None)
    stderr = b"tt-pull-skipped: " + deep + b"\ntt-pull-more: " + deep + b"\n"
    changed = pull_once(remote, home=here, run_command=answering(archive(run_file), stderr=stderr))
    assert changed == {RUN: {"files": 1, "bytes": 11}}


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


def test_what_a_pull_brings_is_written_under_the_store_lock(stores, monkeypatch):
    import contextlib

    from training_tracker.store import trash as trash_store

    far, local, remote = stores
    write_run(far)
    seen = []

    def there():
        return (local / "runs" / RUN).is_dir()

    @contextlib.contextmanager
    def lock(home=None, timeout=None):
        before = there()
        yield
        seen.append((before, there()))

    monkeypatch.setattr(trash_store, "store_lock", lock)
    pull_once(remote, home=local)
    assert (False, True) in seen


def test_a_pull_writes_through_no_link_or_junction_in_the_local_store(tmp_path):
    import os

    from training_tracker.remote import agent, pull

    outside = tmp_path / "outside"
    outside.mkdir()
    (outside / "kept.txt").write_text("not the run's", encoding="utf-8")
    run_dir = tmp_path / "runs" / "r1"
    run_dir.mkdir(parents=True)
    (run_dir / "run.json").write_text("{}", encoding="utf-8")

    def link(target, place):
        try:
            os.symlink(target, place, target_is_directory=True)
        except OSError:
            _winapi = pytest.importorskip("_winapi")
            _winapi.CreateJunction(str(target), str(place))

    link(outside, run_dir / "artifacts")
    with pytest.raises(pull.PullError, match="is a link"):
        pull._target(run_dir, ["artifacts", "weights.bin"])
    assert pull._target(run_dir, ["plain", "weights.bin"]) == run_dir / "plain" / "weights.bin"
    whole = tmp_path / "runs" / "r2"
    link(outside, whole)
    with pytest.raises(pull.PullError, match="is a link"):
        pull._target(whole, ["metrics.jsonl"])
    # The sending side leaves out what a link or junction leads to.
    assert agent._is_link(str(run_dir / "artifacts")) and agent._is_link(str(whole))
    assert not agent._is_link(str(run_dir)) and not agent._is_link(str(tmp_path / "missing"))
    sent = [rel for rel, *_ in agent._changes(str(run_dir), {}, True, 10**9, [])]
    assert sent == ["run.json"]


def test_a_pull_that_stops_at_its_limit_says_that_more_remains(stores, monkeypatch, capsys):
    far, here, remote = stores
    write_run(far)
    # No file fits: the remote stops at this run, and says so where it used to say nothing.
    whole = pull_mod.MAX_PULL_BYTES
    monkeypatch.setattr(pull_mod, "MAX_PULL_BYTES", 1)
    changed = pull_once(remote, home=here)
    assert changed == {RUN: {"files": 0, "bytes": 0, "more": True}}
    monkeypatch.setenv("TT_HOME", str(here))
    monkeypatch.delenv("TT_AGENT", raising=False)
    monkeypatch.chdir(far)
    assert main(["remote", "add", "lab", f"local://{far}"]) == 0
    assert main(["pull", "lab"]) == 0
    said = capsys.readouterr()
    assert "not whole yet: run tt pull again" in said.err and "nothing new" not in said.out
    # The same line stands for a file the remote could not read, and says so.
    assert "could not be read" in said.err
    # With room for it, the next pull brings the run and has nothing to add.
    monkeypatch.setattr(pull_mod, "MAX_PULL_BYTES", whole)
    changed = pull_once(remote, home=here)
    assert changed[RUN]["files"] > 0 and "more" not in changed[RUN]


def test_what_the_remote_says_of_more_is_checked_before_it_is_shown(stores):
    _, here, remote = stores
    run_file = (f"{RUN}/run.json", b'{"id": "x"}', tarfile.REGTYPE, None)
    for said in (b'"../../etc"', b"{not json", b'["' + RUN.encode() + b'"]'):
        stderr = b"tt-pull-more: " + said + b"\n"
        changed = pull_once(
            remote, home=here, run_command=answering(archive(run_file), stderr=stderr)
        )
        assert all("more" not in entry for entry in changed.values()), said


def test_a_directory_that_is_named_as_no_run_is_not_sent(stores):
    far, here, remote = stores
    write_run(far)
    # A copy kept beside the runs has a run's files and no run's name.
    write_run(far, run=RUN + "-bak")
    changed = pull_once(remote, home=here)
    assert set(changed) == {RUN}
    assert not (here / "runs" / (RUN + "-bak")).exists()


def test_a_file_the_remote_could_not_read_is_said_to_remain(stores, monkeypatch):
    import sys
    import types

    from training_tracker.remote import agent

    far, _, _ = stores
    write_run(far)
    real = open

    def unreadable(path, *args, **kwargs):
        if str(path).endswith("scalars.jsonl"):
            raise PermissionError("held by its writer")
        return real(path, *args, **kwargs)

    sent, said = io.BytesIO(), io.StringIO()
    monkeypatch.setattr(agent, "open", unreadable, raising=False)
    monkeypatch.setattr(sys, "stdout", types.SimpleNamespace(buffer=sent))
    monkeypatch.setattr(sys, "stderr", said)
    agent.main({"store": str(far)})
    names = tarfile.open(fileobj=io.BytesIO(sent.getvalue())).getnames()
    # The rest of the run is sent, and the copy is not passed off as whole.
    assert f"{RUN}/run.json" in names and f"{RUN}/metrics/scalars.jsonl" not in names
    assert "tt-pull-more: " + json.dumps(RUN) in said.getvalue()


def test_the_first_run_that_is_not_whole_is_the_one_named(stores, monkeypatch):
    import sys
    import types

    from training_tracker.remote import agent

    far, _, _ = stores
    first, second = "20260101-000000-aaaa", "20260101-000001-bbbb"
    write_run(far, first)
    write_run(far, second, steps=200)
    real = open

    def unreadable(path, *args, **kwargs):
        if first in str(path) and str(path).endswith("scalars.jsonl"):
            raise PermissionError("held by its writer")
        return real(path, *args, **kwargs)

    sent, said = io.BytesIO(), io.StringIO()
    monkeypatch.setattr(agent, "open", unreadable, raising=False)
    monkeypatch.setattr(sys, "stdout", types.SimpleNamespace(buffer=sent))
    monkeypatch.setattr(sys, "stderr", said)
    size = (far / "runs" / second / "metrics" / "scalars.jsonl").stat().st_size
    # Room for the first run's small files, and not for the second run's metrics.
    agent.main({"store": str(far), "max_bytes": size - 1})
    assert "tt-pull-more: " + json.dumps(first) in said.getvalue()
