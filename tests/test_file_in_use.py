"""Files that another process is replacing, deleting or reading at the same moment.

Windows refuses the one that comes second, for some milliseconds. A refused read was taken for
an empty file: `test_detach` once read a run's exit code, and a moment later a status without it.
"""

import sys
from pathlib import Path

import pytest

import training_tracker as tt
from training_tracker import _util, settings
from training_tracker.store import control

windows_only = pytest.mark.skipif(sys.platform != "win32", reason="Windows sharing rules")

STATUS = {"state": "finished", "exit_code": 0}


class Refusing:
    """Refuse the first `times` calls for one file, as Windows does while it is in use."""

    def __init__(self, real, path, times):
        self.real, self.path, self.left = real, Path(path), times

    def __call__(self, *args, **kwargs):
        if self.left and self.path in args:
            self.left -= 1
            raise PermissionError(13, "Permission denied", str(self.path))
        return self.real(*args, **kwargs)

    def method(self):
        """The same as a method of Path: a plain function takes the path as `self`."""
        return lambda *args, **kwargs: self(*args, **kwargs)


@pytest.fixture
def windows_waits(monkeypatch):
    """What a refusal does on Windows, on every system and without the waiting."""
    monkeypatch.setattr(_util, "_REFUSED_TRIES", 40)
    monkeypatch.setattr(_util, "_REFUSED_DELAY_S", 0.0)


def _refuse_reads(monkeypatch, path, times):
    refusing = Refusing(Path.read_text, path, times)
    monkeypatch.setattr(Path, "read_text", refusing.method())
    return refusing


def test_a_status_being_replaced_is_not_an_empty_one(tmp_path, monkeypatch, windows_waits):
    path = tmp_path / "status.json"
    _util.atomic_write_json(path, STATUS)
    refusing = _refuse_reads(monkeypatch, path, 3)
    assert _util.read_json(path, {}) == STATUS
    assert refusing.left == 0


def test_a_change_of_one_field_keeps_the_others(store, monkeypatch, windows_waits):
    run = tt.init(project="in-use")
    try:
        before = _util.read_json(run.paths.status_json)
        _refuse_reads(monkeypatch, run.paths.status_json, 1)
        run._write_status(epochs=3)
        assert _util.read_json(run.paths.status_json) == {**before, "epochs": 3}
    finally:
        run.finish()


def test_a_stop_at_the_end_of_the_epoch_is_not_read_as_stop_now(
    tmp_path, monkeypatch, windows_waits
):
    path = tmp_path / "stop"
    control.request_stop(path, "epoch")
    _refuse_reads(monkeypatch, path, 2)
    assert control.read_stop(path) == "epoch"


def test_a_stop_being_withdrawn_is_not_read_as_stop_now(tmp_path, monkeypatch, windows_waits):
    path = tmp_path / "stop"
    # Refused while the deletion is under way; after it the file is gone.
    _refuse_reads(monkeypatch, path, 2)
    assert control.read_stop(path) is None


def test_a_stop_is_withdrawn_while_the_training_reads_it(tmp_path, monkeypatch, windows_waits):
    path = tmp_path / "stop"
    control.request_stop(path, "epoch")
    monkeypatch.setattr(Path, "unlink", Refusing(Path.unlink, path, 2).method())
    assert control.cancel_stop(path) is True
    assert not path.exists()


def test_a_settings_file_being_replaced_still_counts(tmp_path, monkeypatch, windows_waits):
    path = tmp_path / "config.toml"
    path.write_text("[capture]\nhost_details = false\n", encoding="utf-8")
    _refuse_reads(monkeypatch, path, 2)
    assert settings._read_toml(path) == ({"capture": {"host_details": False}}, None)


def test_a_file_that_stays_refused_is_unreadable(tmp_path, monkeypatch, windows_waits):
    path = tmp_path / "status.json"
    _util.atomic_write_json(path, STATUS)
    _refuse_reads(monkeypatch, path, 10_000)
    assert _util.read_json(path, {}) == {}
    # Something asked for a stop, and what cannot be read is taken for the safer of the two.
    _refuse_reads(monkeypatch, tmp_path / "stop", 10_000)
    assert control.read_stop(tmp_path / "stop") == "step"


def test_a_record_that_stays_refused_is_not_written_back_empty(store, monkeypatch, windows_waits):
    run = tt.init(project="in-use")
    try:
        path = run.paths.status_json
        before = path.read_bytes()
        with monkeypatch.context() as patched:
            _refuse_reads(patched, path, 10_000)
            with pytest.raises(PermissionError):
                run._write_status(epochs=3)
        assert path.read_bytes() == before
    finally:
        run.finish()


def test_a_record_its_permissions_forbid_is_replaced_where_nothing_else_refuses(
    tmp_path, monkeypatch
):
    """Linux and macOS: no wait makes it readable, and no training stops because of it."""
    monkeypatch.setattr(_util, "_REFUSED_TRIES", 1)
    path = tmp_path / "status.json"
    _util.atomic_write_json(path, STATUS)
    _refuse_reads(monkeypatch, path, 1)
    assert _util.read_for_change(path) == {}


def test_a_missing_or_broken_record_is_changed_from_nothing(tmp_path):
    path = tmp_path / "status.json"
    assert _util.read_for_change(path) == {}
    for text in ("", "null", "{broken"):
        path.write_text(text, encoding="utf-8")
        assert _util.read_for_change(path) == {}


def test_a_directory_in_a_files_place_is_not_waited_for(tmp_path, monkeypatch, windows_waits):
    slept = []
    monkeypatch.setattr(_util.time, "sleep", slept.append)
    (tmp_path / "status.json").mkdir()
    assert _util.read_json(tmp_path / "status.json", {}) == {}
    assert slept == []


def test_points_being_replaced_by_a_pull_are_not_missing(tmp_path, monkeypatch, windows_waits):
    from training_tracker.server import indexer

    path = tmp_path / "scalars.jsonl"
    path.write_bytes(b'{"step": 1}\n')
    refusing = Refusing(open, path, 2)
    monkeypatch.setattr("builtins.open", refusing)
    assert _util.read_jsonl(path) == [{"step": 1}] and refusing.left == 0
    refusing.left = 2
    assert indexer._records_before(path, 12) == [{"step": 1}] and refusing.left == 0


def test_an_artifact_the_dashboard_sends_can_be_replaced(tmp_path, monkeypatch, windows_waits):
    new, final = tmp_path / "new", tmp_path / "step-1.pt"
    new.write_bytes(b"new")
    final.write_bytes(b"old")
    monkeypatch.setattr(_util.os, "replace", Refusing(_util.os.replace, final, 2))
    _util.durable_replace(new, final)
    assert final.read_bytes() == b"new"


def test_a_launch_lock_another_launch_reads_is_let_go_of(store, monkeypatch, windows_waits):
    from training_tracker.launcher import guard

    monkeypatch.setenv("TT_AGENT", "1")
    lock = guard.launch_lock_path()
    refusing = Refusing(Path.unlink, lock, 0)
    monkeypatch.setattr(Path, "unlink", refusing.method())
    with guard.launch_lock("20261223-120000-abcd", "cuda"):
        assert lock.is_file()
        refusing.left = 2
    assert refusing.left == 0 and not lock.exists()


def test_a_queue_stop_still_being_written_ends_the_worker(store, monkeypatch, windows_waits):
    from training_tracker.launcher import queue

    queue.request_stop()
    stop = queue._stop_path()
    refusing = Refusing(Path.unlink, stop, 2)
    monkeypatch.setattr(Path, "unlink", refusing.method())
    queue.run_worker()
    assert refusing.left == 0 and not stop.exists()


def _held(path: Path):
    """Open a file as Windows holds one that is being replaced: shared with nobody.

    Returns what lets go of it.
    """
    import ctypes
    from ctypes import wintypes

    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel32.CreateFileW.restype = wintypes.HANDLE
    kernel32.CreateFileW.argtypes = [
        wintypes.LPCWSTR, wintypes.DWORD, wintypes.DWORD, wintypes.LPVOID,
        wintypes.DWORD, wintypes.DWORD, wintypes.HANDLE,
    ]  # fmt: skip
    kernel32.CloseHandle.argtypes = [wintypes.HANDLE]
    generic_read, open_existing = 0x80000000, 3
    handle = kernel32.CreateFileW(str(path), generic_read, 0, None, open_existing, 0, None)
    assert handle not in (None, wintypes.HANDLE(-1).value), ctypes.get_last_error()

    return lambda: kernel32.CloseHandle(handle)


@windows_only
@pytest.mark.parametrize(
    ("action", "answer"),
    [
        (_util.read_json, {"kind": "epoch"}),
        (control.read_stop, "epoch"),
        (control.cancel_stop, True),
    ],
)
def test_windows_refuses_a_held_file_and_then_does_not(tmp_path, monkeypatch, action, answer):
    path = tmp_path / "stop"
    control.request_stop(path, "epoch")
    waits = [_held(path)]
    # Let go of by the first wait, so by a refusal that Windows itself gave.
    monkeypatch.setattr(_util.time, "sleep", lambda seconds: waits.pop()())
    assert action(path) == answer
    assert waits == []
