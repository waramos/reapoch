"""Tests of small helpers in `_util`."""


def test_a_process_that_ended_and_was_not_reaped_is_not_alive(monkeypatch):
    from pathlib import Path

    from training_tracker import _util

    monkeypatch.setattr(_util.sys, "platform", "linux")
    monkeypatch.setattr(_util.os, "kill", lambda pid, signal: None)
    states = {"4242": "Z", "4243": "S"}

    def read_text(self, *args, **kwargs):
        pid = self.parts[-2]
        if pid not in states:
            raise FileNotFoundError(str(self))
        return f"{pid} (a name) with (brackets) {states[pid]} 1 2 3"

    monkeypatch.setattr(Path, "read_text", read_text)
    assert _util.pid_alive(4242) is False and _util.pid_alive(4243) is True
    # Where the state cannot be read, the answer of the signal stands.
    assert _util.pid_alive(4244) is True


def test_a_test_that_undoes_its_patches_stays_in_its_temporary_store(store, monkeypatch):
    import os

    monkeypatch.setenv("TT_BACKEND", "cpu")
    settings_dir = os.environ["TT_CONFIG_DIR"]
    monkeypatch.undo()
    assert "TT_BACKEND" not in os.environ
    assert os.environ["TT_HOME"] == str(store) and os.environ["TT_CONFIG_DIR"] == settings_dir


def test_a_warning_to_a_stderr_nobody_reads_is_not_raised_into_training(monkeypatch):
    from training_tracker import _util

    class Gone:
        def __init__(self, error):
            self.error = error

        def write(self, text):
            raise self.error

        def flush(self):
            raise self.error

    # A killed supervisor leaves the pipe without a reader; a closed stream raises ValueError.
    for error in (BrokenPipeError(32, "Broken pipe"), ValueError("I/O operation on closed file")):
        monkeypatch.setattr(_util.sys, "stderr", Gone(error))
        _util.warn("the checkpoint could not be written")
