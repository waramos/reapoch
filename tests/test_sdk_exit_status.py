"""How a run ends when its script leaves through `sys.exit`, with no launcher watching."""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import pytest

from training_tracker.store import list_runs

SRC = Path(__file__).resolve().parents[1] / "src"


def _run(tmp_path: Path, ending: str) -> tuple[int, dict]:
    home = tmp_path / "home"
    script = tmp_path / "train.py"
    script.write_text(
        "import sys\n"
        "import training_tracker as tt\n"
        "run = tt.init(project='p')\n"
        "run.log({'loss': 1.0})\n"
        f"{ending}\n",
        encoding="utf-8",
    )
    env = {**os.environ, "TT_HOME": str(home), "PYTHONPATH": str(SRC)}
    for name in ("TT_RUN_DIR", "TT_SUPERVISED", "TT_AGENT"):
        env.pop(name, None)
    done = subprocess.run(
        [sys.executable, str(script)], env=env, cwd=tmp_path, capture_output=True, check=False
    )
    (reader,) = list_runs(home)
    return done.returncode, reader.status()


@pytest.mark.parametrize("ending", ["sys.exit(3)", "sys.exit('could not open the data')"])
def test_a_script_that_exits_with_an_error_is_recorded_as_failed(tmp_path, ending):
    code, status = _run(tmp_path, ending)
    assert code != 0
    assert status["state"] == "failed"
    assert status["failure"]["type"] == "SystemExit"


def test_an_exit_with_true_is_code_one(tmp_path):
    code, status = _run(tmp_path, "sys.exit(True)")
    assert code == 1
    assert status["state"] == "failed" and "code 1" in status["failure"]["message"]


CAUGHT = """try:
    sys.exit(1)
except SystemExit:
    pass
run.finish()"""
IN_A_THREAD = """import threading
worker = threading.Thread(target=lambda: sys.exit(1))
worker.start()
worker.join()"""


WENT_ON = """try:
    sys.exit(2)
except SystemExit:
    pass
run.log({'loss': 0.5})"""
ON_ITS_WAY_OUT = """try:
    sys.exit(2)
finally:
    run.log({'loss': 0.5})"""


AT_EXIT = """import atexit
atexit.register(lambda: run.log({'final': 1.0}))
sys.exit(2)"""


def test_an_exit_handler_that_logs_is_not_the_script_carrying_on(tmp_path):
    code, status = _run(tmp_path, AT_EXIT)
    assert code == 2
    assert status["state"] == "failed" and "code 2" in status["failure"]["message"]


def test_an_exit_still_on_its_way_out_is_not_forgotten_by_a_log_in_finally(tmp_path):
    code, status = _run(tmp_path, ON_ITS_WAY_OUT)
    assert code == 2
    assert status["state"] == "failed" and "code 2" in status["failure"]["message"]


@pytest.mark.parametrize(
    "ending", ["sys.exit(0)", "sys.exit()", "pass", CAUGHT, IN_A_THREAD, WENT_ON]
)
def test_a_script_that_exits_cleanly_is_recorded_as_finished(tmp_path, ending):
    code, status = _run(tmp_path, ending)
    assert code == 0
    assert status["state"] == "finished" and status["failure"] is None
