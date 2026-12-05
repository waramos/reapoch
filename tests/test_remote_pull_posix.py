"""`tt pull` on a POSIX disk: the permissions it gives, and what it does with links.

Everything here needs permission bits or the freedom to make a link, so it runs on Linux and
macOS and is skipped on Windows. The stores are temporary and the transport is `local://`.
"""

from __future__ import annotations

import json
import os
import stat
import tarfile

import pytest
from test_remote_pull import answering, archive

import training_tracker as tt
from training_tracker.remote.pull import PullError, pull_once
from training_tracker.remote.transport import parse_url
from training_tracker.store import RunReader
from training_tracker.store.bundle import export_run, import_run

RUN = "20261116-090000-abcd"
pytestmark = pytest.mark.skipif(os.name != "posix", reason="permission bits and links on POSIX")


def make_far(far):
    root = far / "runs" / RUN
    for directory in ("metrics", "control", "checkpoints", "artifacts"):
        (root / directory).mkdir(parents=True)
    files = {
        "run.json": json.dumps({"id": RUN, "project": "p"}),
        "status.json": json.dumps({"state": "finished"}),
        "launch.json": json.dumps({"command": ["python", "t.py"], "cwd": "/x"}),
        "metrics/scalars.jsonl": '{"step":0,"t":1.0,"m":{"loss":1}}\n',
        "artifacts/dirty.patch": "diff\n",
    }
    for name, content in files.items():
        (root / name).write_text(content, encoding="utf-8", newline="\n")


@pytest.fixture
def pulling(tmp_path):
    """The run on the far side, the store here (not yet made), and the remote between them."""
    far, here = tmp_path / "far", tmp_path / "here"
    far.mkdir()
    make_far(far)
    return far / "runs" / RUN, here, parse_url(f"local://{far}", name="lab")


@pytest.fixture(params=[0o022, 0o077], ids=["umask022", "umask077"])
def mask(request):
    old = os.umask(request.param)
    yield request.param
    os.umask(old)


def modes(base):
    paths = [base, *sorted(base.rglob("*"))]
    return {
        "directories": {stat.S_IMODE(p.stat().st_mode) for p in paths if p.is_dir()},
        "files": {stat.S_IMODE(p.stat().st_mode) for p in paths if p.is_file()},
    }


# --- permissions ----------------------------------------------------------------


def test_a_pulled_run_is_as_private_as_one_made_or_imported_here(tmp_path, pulling, mask, store):
    _, here, remote = pulling
    private = {"directories": {0o700}, "files": {0o666 & ~mask}}
    pull_once(remote, home=here)
    assert stat.S_IMODE(here.stat().st_mode) == 0o700
    assert modes(here / "runs") == private
    # A store that was already there, as after `tt remote add`, gets the same.
    there = tmp_path / "there"
    (there / "runs").mkdir(parents=True, mode=0o700)
    pull_once(remote, home=there)
    assert modes(there / "runs") == private
    # What the SDK and an import give, for comparison: a pulled run is no more open.
    run = tt.init(project="p", argv=[])
    run.log({"loss": 1.0})
    run.finish()
    assert modes(store / "runs") == private
    import_run(export_run(RunReader(run.dir), tmp_path / "b.zip"), home=tmp_path / "imported")
    assert modes(tmp_path / "imported" / "runs") == private


def test_a_pull_leaves_the_permissions_of_directories_already_there(pulling, mask):
    _, here, remote = pulling
    (here / "runs").mkdir(parents=True)
    here.chmod(0o755)
    (here / "runs").chmod(0o755)
    pull_once(remote, home=here)
    assert stat.S_IMODE(here.stat().st_mode) == 0o755
    assert stat.S_IMODE((here / "runs").stat().st_mode) == 0o755
    assert stat.S_IMODE((here / "runs" / RUN).stat().st_mode) == 0o700


# --- links on the far side ------------------------------------------------------


def test_links_in_a_remote_run_are_not_followed(tmp_path, pulling):
    source, here, remote = pulling
    outside = tmp_path / "outside"
    outside.mkdir()
    (outside / "secret.txt").write_text("outside", encoding="utf-8")
    (source / "file-link").symlink_to(outside / "secret.txt")
    (source / "dir-link").symlink_to(outside, target_is_directory=True)
    os.link(outside / "secret.txt", source / "hard-link")
    pull_once(remote, home=here)
    local = here / "runs" / RUN
    assert not (local / "file-link").exists()
    assert not (local / "dir-link").exists()
    # Another name for a file is that file: it comes, as a file of its own.
    assert (local / "hard-link").read_text(encoding="utf-8") == "outside"
    assert (local / "hard-link").stat().st_nlink == 1


def test_a_remote_run_that_is_a_link_is_not_pulled(tmp_path, pulling):
    source, here, remote = pulling
    moved = tmp_path / "outside-run"
    source.rename(moved)
    source.symlink_to(moved, target_is_directory=True)
    assert pull_once(remote, home=here) == {}
    assert not (here / "runs" / RUN).exists()


@pytest.mark.parametrize("kind", [tarfile.SYMTYPE, tarfile.LNKTYPE], ids=["symlink", "hardlink"])
def test_a_link_in_the_archive_is_refused(pulling, kind):
    _, here, remote = pulling
    payload = archive((f"{RUN}/link", b"", kind, None))
    with pytest.raises(PullError, match="not a regular file"):
        pull_once(remote, home=here, run_command=answering(payload))


# --- links on this side ---------------------------------------------------------


@pytest.mark.parametrize("position", ["file", "directory", "run", "launch"])
def test_nothing_is_written_through_a_link_in_a_pulled_run(tmp_path, pulling, position):
    _, here, remote = pulling
    pull_once(remote, home=here)
    local = here / "runs" / RUN
    outside = tmp_path / "outside"
    outside.mkdir()
    victim = outside / "victim"
    victim.write_text("unchanged", encoding="utf-8")
    rel = "payload"
    if position == "file":
        (local / "payload").symlink_to(victim)
    elif position == "directory":
        (local / "linked").symlink_to(outside, target_is_directory=True)
        rel = "linked/payload"
    elif position == "run":
        # The whole run stands elsewhere and a link is in its place. The place it leads to
        # has no launch.json, which is what used to be written before the link was seen.
        local.rename(tmp_path / "old-run")
        local.symlink_to(outside, target_is_directory=True)
    else:
        # A link that leads nowhere yet: writing to it would make the file it names.
        (local / "launch.json").unlink()
        (local / "launch.json").symlink_to(outside / "made")
    payload = archive((f"{RUN}/{rel}", b"changed", tarfile.REGTYPE, None))
    with pytest.raises(PullError, match="is a link"):
        pull_once(remote, home=here, run_command=answering(payload))
    assert victim.read_text(encoding="utf-8") == "unchanged"
    assert [path.name for path in outside.iterdir()] == ["victim"]


@pytest.mark.parametrize("kind", ["symlink", "hardlink", "file"])
def test_what_an_earlier_pull_left_as_its_temporary_file_is_replaced_not_written_to(
    tmp_path, pulling, kind
):
    _, here, remote = pulling
    pull_once(remote, home=here)
    local = here / "runs" / RUN
    victim = tmp_path / "victim"
    victim.write_text("unchanged", encoding="utf-8")
    temporary = local / "payload.tt-pull"
    if kind == "symlink":
        temporary.symlink_to(victim)
    elif kind == "hardlink":
        os.link(victim, temporary)
    else:
        temporary.write_text("half a file from a pull that stopped", encoding="utf-8")
    payload = archive((f"{RUN}/payload", b"changed", tarfile.REGTYPE, None))
    pull_once(remote, home=here, run_command=answering(payload))
    assert victim.read_text(encoding="utf-8") == "unchanged"
    assert victim.stat().st_nlink == 1
    assert not (local / "payload").is_symlink()
    assert (local / "payload").read_bytes() == b"changed"
    assert not temporary.exists() and not temporary.is_symlink()


def test_a_link_in_place_of_a_run_this_remote_never_sent_is_left_alone(tmp_path, pulling):
    _, here, remote = pulling
    outside = tmp_path / "outside"
    outside.mkdir()
    (here / "runs").mkdir(parents=True)
    (here / "runs" / RUN).symlink_to(outside, target_is_directory=True)
    assert pull_once(remote, home=here) == {}
    assert list(outside.iterdir()) == []


@pytest.mark.parametrize("append", [False, True], ids=["whole", "append"])
def test_a_second_name_for_a_pulled_file_sees_appends_but_not_replacements(
    tmp_path, pulling, append
):
    # A limit, written down in docs/limits.md: a log that grows is appended to in place, as
    # the SDK appends to its own, so a hard link to it elsewhere grows with it.
    source, here, remote = pulling
    pull_once(remote, home=here)
    other = tmp_path / "other-name"
    target = here / "runs" / RUN / "metrics" / "scalars.jsonl"
    initial = target.read_bytes()
    os.link(target, other)
    far_log = source / "metrics" / "scalars.jsonl"
    if append:
        with far_log.open("ab") as stream:
            stream.write(b"tail\n")
    else:
        far_log.write_bytes(b"new\n")
    pull_once(remote, home=here)
    assert other.read_bytes() == (initial + b"tail\n" if append else initial)
    assert target.stat().st_nlink == (2 if append else 1)
