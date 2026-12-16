#!/bin/sh
# Checks Reapoch on an Apple Silicon Mac: makes a Python environment in this
# folder, installs PyTorch and the Reapoch wheel into it, runs a short training
# check on the Mac's GPU (MPS), and leaves results.zip here.
#
# Run it from the folder that holds this script, one reapoch-*.whl,
# examples.zip and job.py:   sh mac.sh
#
# It needs no administrator rights and writes only inside this folder.
set -eu

if [ "$(uname -s)" != Darwin ]; then
    echo "This check is for macOS." >&2
    exit 2
fi
if [ "$(uname -m)" != arm64 ]; then
    echo "This needs an Apple Silicon Mac (M1 or newer) and a terminal that is not running under Rosetta." >&2
    exit 2
fi

kit=$(pwd -P)
# Everything that is downloaded stays in this folder, so deleting it removes it all.
export UV_CACHE_DIR="$kit/.uv-cache"
export UV_PYTHON_INSTALL_DIR="$kit/.uv-python"
export PIP_CACHE_DIR="$kit/.pip-cache"
export XDG_CACHE_HOME="$kit/.cache"
export PYTHONNOUSERSITE=1

set -- ./reapoch-*.whl
if [ "$#" -ne 1 ] || [ ! -f "$1" ] || [ ! -f examples.zip ] || [ ! -f job.py ]; then
    echo "Put exactly one reapoch wheel, examples.zip and job.py in this folder beside mac.sh, then run it again." >&2
    exit 2
fi
wheel=$1

python_ok() {
    command -v python3 >/dev/null 2>&1 &&
        python3 -c 'import platform, sys; raise SystemExit(sys.version_info < (3, 11) or platform.machine() != "arm64")'
}

if [ ! -x .venv/bin/python ]; then
    if command -v uv >/dev/null 2>&1; then
        # uv fetches its own Python 3.12 into this folder if the Mac has none new enough.
        uv venv --python 3.12 --seed .venv
    elif python_ok; then
        python3 -m venv .venv
    else
        cat >&2 <<'MESSAGE'
This needs Python 3.11 or newer, and the Mac's own python3 is older or missing.
The quickest fix is uv, which brings its own Python and needs no administrator rights:

    curl -LsSf https://astral.sh/uv/install.sh | sh

Then open a new terminal window, come back to this folder, and run:  sh mac.sh
(Homebrew works as well:  brew install python@3.12)
MESSAGE
        exit 2
    fi
fi

echo "Installing PyTorch and Reapoch into $kit/.venv (a few hundred MB the first time)..."
.venv/bin/python -m pip install --quiet torch torchvision "$wheel"

.venv/bin/python - <<'PYCONFIG'
import json
from pathlib import Path

kit = Path.cwd()
config = {
    "work": str(kit / "work"),
    "out": str(kit / "results.zip"),
    "examples_zip": str(kit / "examples.zip"),
    "backend": "mps",
    "quick": True,
}
(kit / "config.json").write_text(json.dumps(config) + "\n", encoding="utf-8")
PYCONFIG

echo "Running the check. It trains a small model a few times and takes several minutes..."
rm -f .job-status
# A pipeline's status is tee's, so job.py's own goes through a file, and `|| job_status=$?`
# stops set -e ending the group before it is written. A Ctrl+C reaches job.py, which packs
# what it has into results.zip and exits 130: until it has, the traps keep this shell and the
# one that writes the status from ending, and tee -i keeps writing job.log.
trap : INT
{
    trap : INT
    job_status=0
    .venv/bin/python job.py --config config.json 2>&1 || job_status=$?
    echo "$job_status" > .job-status
} | tee -i job.log
trap - INT
status=$(cat .job-status 2>/dev/null || echo 1)
rm -f .job-status

echo
if [ -f results.zip ]; then
    echo "Done. Results: $kit/results.zip"
    echo "It holds the machine's hardware description and the check's output. Look through"
    echo "machine.txt and doctor.txt inside it before sending it on, if you would like to."
else
    echo "No results.zip was made. Please send back job.log instead: $kit/job.log" >&2
fi
exit "$status"
