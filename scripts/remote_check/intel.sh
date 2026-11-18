#!/bin/sh
# Checks Reapoch on a Linux PC with an Intel GPU: makes a Python environment in
# this folder with the XPU build of PyTorch, runs a short check on the GPU,
# and leaves results.zip here.
#
# Run it from the folder that holds this script, one reapoch-*.whl,
# examples.zip and job.py:   sh intel.sh
#
# It needs no administrator rights, never uses sudo, never installs a driver,
# and writes only inside this folder.
set -eu

if [ "$(uname -s)" != Linux ]; then
    echo "This check is for Linux." >&2
    exit 2
fi
if [ "$(uname -m)" != x86_64 ]; then
    echo "This needs 64-bit Linux (x86_64); PyTorch XPU wheels are not published for this architecture." >&2
    exit 2
fi

kit=$(pwd -P)
# Everything downloaded or configured stays in this folder, so deleting it removes it all.
export UV_CACHE_DIR="$kit/.uv-cache"
export UV_PYTHON_INSTALL_DIR="$kit/.uv-python"
export PIP_CACHE_DIR="$kit/.pip-cache"
export XDG_CACHE_HOME="$kit/.cache"
export PYTHONNOUSERSITE=1
export TT_HOME="$kit/.tt-home"
export TT_CONFIG_DIR="$kit/.tt-config"
export TT_PROJECT_DIR=""

sysfs_root=${REAPOCH_SYSFS_ROOT:-/sys}

has_intel_gpu() {
    for dev in "$sysfs_root"/class/drm/card*/device "$sysfs_root"/bus/pci/devices/*; do
        case "$dev" in
            */card*-*/device) continue ;;
        esac
        [ -f "$dev/vendor" ] && [ -f "$dev/class" ] || continue
        read -r vendor < "$dev/vendor" || vendor=""
        read -r pci_class < "$dev/class" || pci_class=""
        case "$vendor" in
            0x8086|0X8086)
                case "$pci_class" in
                    0x03*|0X03*) return 0 ;;
                esac
                ;;
        esac
    done
    return 1
}

if ! has_intel_gpu; then
    echo "No Intel GPU found in sysfs (expected PCI vendor 0x8086 with a display class 0x03*)." >&2
    exit 2
fi

has_lib() {
    lib_prefix=$1
    lib_dirs=${REAPOCH_LIB_DIRS:-${LD_LIBRARY_PATH:-}:/lib:/lib64:/usr/lib:/usr/lib64:/usr/lib/x86_64-linux-gnu:/usr/local/lib:/usr/local/lib64:/run/opengl-driver/lib}
    old_ifs=$IFS
    IFS=:
    for dir in $lib_dirs; do
        [ -n "$dir" ] || continue
        for candidate in "$dir"/"$lib_prefix"*; do
            if [ -e "$candidate" ]; then
                IFS=$old_ifs
                return 0
            fi
        done
    done
    IFS=$old_ifs
    if [ -z "${REAPOCH_LIB_DIRS:-}" ] && command -v ldconfig >/dev/null 2>&1; then
        case "$(ldconfig -p 2>/dev/null || true)" in
            *"$lib_prefix"*) return 0 ;;
        esac
    fi
    return 1
}

if ! has_lib "libze_loader.so" || ! has_lib "libze_intel_gpu.so"; then
    cat >&2 <<'DRIVER_MSG'
Warning: Intel Level Zero runtime (libze_loader.so / libze_intel_gpu.so) was not found.
Install the GPU driver packages first (this script never uses sudo or installs drivers):
  On Ubuntu: libze-intel-gpu1 libze1 intel-opencl-icd (from Intel's package archive)
Continuing anyway; if XPU is unavailable, job.py will record that.
DRIVER_MSG
fi

set -- ./reapoch-*.whl
if [ "$#" -ne 1 ] || [ ! -f "$1" ] || [ ! -f examples.zip ] || [ ! -f job.py ]; then
    echo "Put exactly one reapoch wheel, examples.zip and job.py in this folder beside intel.sh, then run it again." >&2
    exit 2
fi
wheel=$kit/${1#./}

python_ok() {
    command -v python3 >/dev/null 2>&1 &&
        python3 -c 'import ensurepip, sys; raise SystemExit(sys.version_info < (3, 11))' 2>/dev/null
}

if [ ! -x .kit-venv/bin/python ]; then
    if command -v uv >/dev/null 2>&1; then
        # uv fetches its own Python 3.12 into this folder if the host has none new enough.
        uv venv --python 3.12 --seed .kit-venv
    elif python_ok; then
        python3 -m venv .kit-venv
    else
        cat >&2 <<'MESSAGE'
This needs Python 3.11 or newer (with venv/ensurepip), and python3 is older or missing.
The quickest fix is uv, which brings its own Python and needs no administrator rights:

    curl -LsSf https://astral.sh/uv/install.sh | sh

Then open a new terminal window, come back to this folder, and run:  sh intel.sh
MESSAGE
        exit 2
    fi
fi

.kit-venv/bin/python -m pip install --quiet --no-deps "$wheel"

run_tt() {
    if [ -x "$kit/.kit-venv/bin/tt" ]; then
        "$kit/.kit-venv/bin/tt" "$@"
    elif command -v tt >/dev/null 2>&1; then
        tt "$@"
    else
        "$kit/.kit-venv/bin/python" -m training_tracker.launcher.cli "$@"
    fi
}

echo "Creating XPU environment in $kit/.venv (this downloads PyTorch XPU wheels the first time)..."
if [ ! -x .venv/bin/python ]; then
    if command -v uv >/dev/null 2>&1; then
        run_tt env create xpu-check --tool uv --python 3.12 --torch xpu --path "$kit/.venv"
    else
        run_tt env create xpu-check --tool venv --torch xpu --path "$kit/.venv"
    fi
fi

if command -v uv >/dev/null 2>&1; then
    uv pip install --quiet --python "$kit/.venv/bin/python" --no-deps "$wheel"
else
    "$kit/.venv/bin/python" -m pip install --quiet --no-deps "$wheel"
fi

.venv/bin/python - <<'PYCONFIG'
import json
from pathlib import Path

kit = Path.cwd()
config = {
    "work": str(kit / "work"),
    "out": str(kit / "results.zip"),
    "examples_zip": str(kit / "examples.zip"),
    "backend": "xpu",
    "quick": True,
}
(kit / "config.json").write_text(json.dumps(config) + "\n", encoding="utf-8")
PYCONFIG

echo "Running the check. It trains a small model and takes several minutes..."
rm -f .job-status
{
    .venv/bin/python job.py --config config.json 2>&1
    echo "$?" > .job-status
} | tee job.log
status=$(cat .job-status 2>/dev/null || echo 1)
rm -f .job-status

echo
if [ -f results.zip ]; then
    echo "Done. Results: $kit/results.zip"
    echo "It holds summary.json, machine.txt, xpu_machine.json, intel_hwmon.json,"
    echo "doctor.txt, smoke.txt, xpu_smoke.json, run reports, and exported bundles."
    echo "Look through machine.txt and doctor.txt inside it before sending it on, if you would like to."
else
    echo "No results.zip was made. Please send back job.log instead: $kit/job.log" >&2
fi
exit "$status"
