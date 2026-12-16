"""Stand-ins for the tests of the kits' shell scripts, mac.sh and intel.sh. Not a test module.

Nothing here looks at the machine: a test writes these stand-ins into a folder of its own
and gives the script a `PATH` that holds that folder and nothing else.
"""

import json
import os
import shutil
import signal
import subprocess
import sys
import time
import zipfile
from pathlib import Path

import pytest

REMOTE_CHECK = Path(__file__).resolve().parents[1] / "scripts" / "remote_check"

# Like the real tee: it copies its input line by line to the file named last, and it
# ignores SIGINT when given -i. It says when it does, so that a test does not press
# Ctrl+C before it is ready to ignore it.
FAKE_TEE = """import pathlib, signal, sys
if "-i" in sys.argv[1:]:
    signal.signal(signal.SIGINT, signal.SIG_IGN)
    pathlib.Path("tee-ignores-ctrl-c").touch()
with open(sys.argv[-1], "w", encoding="utf-8") as log:
    for line in sys.stdin:
        log.write(line)
        log.flush()
        sys.stdout.write(line)
        sys.stdout.flush()
"""

# The scripts read files with cat and print their messages with `cat <<EOF`.
FAKE_CAT = """import pathlib, sys
text = pathlib.Path(sys.argv[1]).read_text() if sys.argv[1:] else sys.stdin.read()
sys.stdout.write(text)
"""

FAKE_RM = "import pathlib, sys\n[pathlib.Path(p).unlink(missing_ok=True) for p in sys.argv[2:]]\n"

# Fails the way job.py records a failure, with a status that is neither 0 nor 1, so that
# a script that passes on another status than job.py's is caught.
FAILING_JOB = """import pathlib
pathlib.Path("results.zip").write_bytes(b"fake archive")
print("fake job failure recorded", flush=True)
raise SystemExit(3)
"""

# The real job.py, with its first step replaced by a wait for Ctrl+C: what a script gets
# is the real job's answer to it, which packs results.zip and exits with 130.
INTERRUPTIBLE_JOB = f"""import importlib.util, pathlib, sys, time
spec = importlib.util.spec_from_file_location("job", {str(REMOTE_CHECK / "job.py")!r})
job = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = job
spec.loader.exec_module(job)

def wait_for_ctrl_c(*args, **kwargs):
    pathlib.Path("job-started").touch()
    time.sleep(60)
    raise SystemExit("no Ctrl+C came")

job._step_machine_info = wait_for_ctrl_c
raise SystemExit(job.main())
"""

SHELLS = [
    pytest.param(["dash"], id="dash"),  # sh on Debian and Ubuntu
    pytest.param(["bash", "--posix"], id="bash-posix"),  # sh on macOS: bash in POSIX mode
]


def write_tool(tools: Path, name: str, source: str) -> None:
    """Put a stand-in for a command in `tools`, as a Python script that runs as a program."""
    path = tools / name
    path.write_text(f"#!{sys.executable}\n" + source, encoding="utf-8")
    path.chmod(0o755)


def _wait_for(path: Path, proc: subprocess.Popen, seconds: float) -> bool:
    deadline = time.monotonic() + seconds
    while not path.exists():
        if proc.poll() is not None or time.monotonic() > deadline:
            return False
        time.sleep(0.05)
    return True


def press_ctrl_c_during_job(
    shell: list[str], script: Path, kit: Path, env: dict[str, str]
) -> tuple[int, str, str]:
    """Run a kit script and, once its job.py runs, send SIGINT to the script's process group.

    That is what a terminal does on Ctrl+C: every process in the foreground group gets it.
    """
    found = shutil.which(shell[0])
    if found is None:
        pytest.skip(f"{shell[0]} is not installed")
    proc = subprocess.Popen(
        [found, *shell[1:], str(script)],
        cwd=kit,
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        start_new_session=True,
    )
    try:
        if not _wait_for(kit / "job-started", proc, 60):
            out, err = proc.communicate(timeout=60)
            raise AssertionError(f"job.py never started:\n{out}\n{err}")
        # tee starts beside job.py and may not have set itself up yet.
        _wait_for(kit / "tee-ignores-ctrl-c", proc, 5)
        os.killpg(proc.pid, signal.SIGINT)
        out, err = proc.communicate(timeout=60)
    finally:
        try:
            os.killpg(proc.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        proc.wait()
    return proc.returncode, out, err


def check_results_after_ctrl_c(kit: Path, status: int, out: str, err: str) -> None:
    """What a kit script must leave after a Ctrl+C during job.py."""
    seen = f"status {status}\n--- stdout\n{out}\n--- stderr\n{err}"
    # job.py's own status, not tee's, and not the shell ending on the signal (-2).
    assert status == 130, seen
    # The script went on after job.py ended, rather than ending with it.
    assert "VERDICT: INTERRUPTED" in out and "Done. Results:" in out, seen
    # tee went on writing the log after the Ctrl+C.
    assert "VERDICT: INTERRUPTED" in (kit / "job.log").read_text(encoding="utf-8"), seen
    assert not (kit / ".job-status").exists(), seen
    with zipfile.ZipFile(kit / "results.zip") as archive:
        summary = json.loads(archive.read("summary.json"))
    assert summary["interrupted"] and not summary["passed"], summary
