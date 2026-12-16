"""scripts/remote_check/colab.sh against stand-ins for colab, uv and tt.

Nothing here touches the network or Colab: each stand-in is a small script in a folder of
the test's own, put first on the driver's `PATH`.
"""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

COLAB_SH = Path(__file__).resolve().parents[1] / "scripts" / "remote_check" / "colab.sh"

# Like the real `colab exec`, it ends with 0 whatever the job did: job.py ends by raising
# SystemExit in the kernel, which the tool does not pass on. `download` writes the
# archive the job would have packed, with the summary FAKE_SUMMARY says.
FAKE_COLAB = """#!/usr/bin/env bash
case "$1" in
    exec) [[ "$*" == *" -f "* ]] || cat >/dev/null ;;
    download)
        "$PYTHON" -c 'import json, sys, zipfile
kind = sys.argv[2]
steps = [{"name": "doctor", "passed": True}, {"name": "train seed 0", "passed": kind == "passed"}]
with zipfile.ZipFile(sys.argv[1], "w") as archive:
    if kind != "missing":
        archive.writestr("summary.json", json.dumps({"passed": kind == "passed", "steps": steps}))
' "${@: -1}" "$FAKE_SUMMARY" ;;
esac
exit 0
"""
FAKE_UV = """#!/usr/bin/env bash
while [[ $# -gt 0 ]]; do
    if [[ "$1" == "--out-dir" ]]; then : > "$2/reapoch-0.1.0-py3-none-any.whl"; fi
    shift
done
"""
# The live pull runs until it is asked to end; the final pull fails, as when Colab
# refuses a second `colab ssh`.
FAKE_TT = """#!/usr/bin/env bash
if [[ "$*" == *--follow* ]]; then
    trap 'exit 0' TERM
    while ((SECONDS < 60)); do sleep 0.1; done
fi
exit 1
"""


def _drive(tmp_path: Path, *args: str, summary: str, tt: bool = False) -> tuple[int, str]:
    bash = shutil.which("bash")
    if sys.platform == "win32" or bash is None:
        pytest.skip("the driver needs bash on Linux or macOS")
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    tools = {"colab": FAKE_COLAB, "uv": FAKE_UV, **({"tt": FAKE_TT} if tt else {})}
    for name, text in tools.items():
        (bin_dir / name).write_text(text, encoding="utf-8", newline="\n")
        (bin_dir / name).chmod(0o755)
    env = {
        **{k: v for k, v in os.environ.items() if k != "REAPOCH_COLAB_KEY"},
        "PATH": os.pathsep.join([str(bin_dir), os.environ["PATH"]]),
        "PYTHON": sys.executable,
        "FAKE_SUMMARY": summary,
    }
    if not tt:
        # A tt elsewhere on PATH would follow the stand-in session.
        args = ("--no-follow", *args)
    done = subprocess.run(
        [bash, COLAB_SH.as_posix(), *args],
        cwd=tmp_path,
        env=env,
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
    )
    return done.returncode, done.stdout + done.stderr


def test_a_check_that_passed_ends_with_0(tmp_path):
    code, output = _drive(tmp_path, summary="passed")
    assert code == 0, output
    assert "Results saved to" in output and "Error" not in output


def test_a_check_that_failed_is_not_reported_as_a_success(tmp_path):
    code, output = _drive(tmp_path, summary="failed")
    assert code == 1, output
    assert "Error: the check failed on Colab: train seed 0." in output


def test_an_archive_without_a_summary_is_not_a_success(tmp_path):
    code, output = _drive(tmp_path, summary="missing")
    assert code == 1, output
    assert "Error: no readable summary in the results archive" in output


def test_after_a_live_pull_the_bundles_replace_its_partial_copies(tmp_path):
    # The live pull put some runs in the store, and the final pull failed: a plain
    # `tt import` refuses a run that is already there.
    code, output = _drive(tmp_path, summary="passed", tt=True)
    assert code == 0, output
    assert "the final pull failed" in output
    assert 'do tt import --force "$b"; done' in output


def test_without_a_live_pull_the_bundles_are_imported_plainly(tmp_path):
    code, output = _drive(tmp_path, summary="passed")
    assert code == 0, output
    assert 'do tt import "$b"; done' in output
