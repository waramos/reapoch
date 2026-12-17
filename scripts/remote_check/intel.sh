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
# Removed, not set empty. tt reads an empty TT_PROJECT_DIR as "no project settings" and a
# missing one as "the tt.toml in this folder, or above it up to the top of a git checkout",
# and Windows PowerShell 5.1 cannot set a variable empty, so intel.ps1 removes it too, and
# the two scripts agree. job.py turns project settings off for everything it runs.
unset TT_PROJECT_DIR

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

# Intel's discrete and data-centre GPUs, by the names lspci gives them (pci.ids): Arc, DG2,
# Battlemage, and Data Center GPU Flex and Max. Arc also covers the integrated Arc graphics
# of Core Ultra processors. Turning UHD and Iris graphics away here saves downloading
# several GB of PyTorch before finding out that they are not supported. intel.ps1 accepts
# the same names, and REAPOCH_ANY_INTEL_GPU=1 lets through a GPU that they miss.
supported_intel_gpu() {
    case " $1 " in
        *[![:alnum:]]Arc[![:alnum:]]* | *[![:alnum:]]DG2[![:alnum:]]*) return 0 ;;
        *Battlemage* | *"Data Center GPU"* | *"Ponte Vecchio"*) return 0 ;;
    esac
    return 1
}

if [ "${REAPOCH_ANY_INTEL_GPU:-}" != 1 ]; then
    if ! command -v lspci >/dev/null 2>&1; then
        echo "This check reads the GPU's name with lspci, which is not installed (it comes with pciutils)." >&2
        echo "Install pciutils and run it again, or for an Arc or Data Center GPU:  REAPOCH_ANY_INTEL_GPU=1 sh intel.sh" >&2
        exit 2
    fi
    pci_list=$(lspci -nn -d 8086: 2>/dev/null) || pci_list=""
    gpu_names=""
    gpu_supported=""
    while IFS= read -r line; do
        # 00:02.0 VGA compatible controller [0300]: Intel Corporation NAME [8086:xxxx] (rev xx)
        case $line in
            *" [03"??"]: "*) name=${line#*"]: "} ;;
            *) continue ;;
        esac
        name=${name%" [8086:"*}
        gpu_names="${gpu_names:+$gpu_names; }$name"
        if supported_intel_gpu "$name"; then
            gpu_supported=1
        fi
    done <<PCI_LIST
$pci_list
PCI_LIST
    if [ -z "$gpu_names" ]; then
        echo "lspci lists no Intel display controller, so this check cannot tell which Intel GPU this is." >&2
        echo "If it is an Arc or Data Center GPU, run:  REAPOCH_ANY_INTEL_GPU=1 sh intel.sh" >&2
        exit 2
    fi
    if [ -z "$gpu_supported" ]; then
        echo "Found $gpu_names, which this check does not support: it needs an Intel Arc or Data Center GPU, and integrated UHD and Iris graphics are not supported." >&2
        echo "If this is an Arc or Data Center GPU that lspci names otherwise, run:  REAPOCH_ANY_INTEL_GPU=1 sh intel.sh" >&2
        exit 2
    fi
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
    echo "It holds summary.json, machine.txt, xpu_machine.json, intel_hwmon.json,"
    echo "doctor.txt, smoke.txt, xpu_smoke.json, run reports, and exported bundles."
    echo "Look through machine.txt and doctor.txt inside it before sending it on, if you would like to."
else
    echo "No results.zip was made. Please send back job.log instead: $kit/job.log" >&2
fi
exit "$status"
