#!/usr/bin/env bash
# Run remote GPU verification on Google Colab via google-colab-cli.
# Requires Linux or macOS (google-colab-cli does not support native Windows).

set -euo pipefail

GPU="T4"
QUICK="false"
FOLLOW="true"
IDENTITY="${REAPOCH_COLAB_KEY:-}"

usage() {
    cat <<'EOF'
Usage: colab.sh [--quick] [--gpu NAME] [--no-follow] [--identity KEY]

Options:
  --quick          Pass quick=true in config (caps benchmark data with limit=96)
  --gpu NAME       Colab GPU runtime type: T4, L4, G4, A100, or H100 (default: T4)
  --no-follow      Do not pull the runs into the local store while they train
  --identity KEY   SSH key for `colab ssh`, which the live pull uses
                   (default: $REAPOCH_COLAB_KEY, else colab's own default key)
  -h, --help       Show this help message and exit
EOF
}

while [[ $# -gt 0 ]]; do
    case "$1" in
        --quick)
            QUICK="true"
            shift
            ;;
        --gpu)
            if [[ $# -lt 2 || -z "$2" ]]; then
                echo "Error: --gpu requires a value" >&2
                exit 2
            fi
            GPU="$2"
            shift 2
            ;;
        --gpu=*)
            GPU="${1#--gpu=}"
            if [[ -z "$GPU" ]]; then
                echo "Error: --gpu= requires a non-empty value" >&2
                exit 2
            fi
            shift
            ;;
        --no-follow)
            FOLLOW="false"
            shift
            ;;
        --identity)
            if [[ $# -lt 2 || -z "$2" ]]; then
                echo "Error: --identity requires a key file" >&2
                exit 2
            fi
            IDENTITY="$2"
            shift 2
            ;;
        -h|--help)
            usage
            exit 0
            ;;
        *)
            echo "Error: unknown argument: $1" >&2
            usage >&2
            exit 2
            ;;
    esac
done

if ! command -v colab >/dev/null 2>&1; then
    cat >&2 <<'EOF'
Error: 'colab' command not found on PATH.
Install Google Colab CLI on Linux or macOS with:
  uv tool install google-colab-cli
Then sign in before rerunning this script.
EOF
    exit 1
fi

PYTHON_BIN="${PYTHON:-}"
if [[ -z "$PYTHON_BIN" ]]; then
    if command -v python3 >/dev/null 2>&1; then
        PYTHON_BIN="python3"
    elif command -v python >/dev/null 2>&1; then
        PYTHON_BIN="python"
    else
        echo "Error: python3 or python not found on PATH." >&2
        exit 1
    fi
fi

# The wheel is built with uv when it is installed (the Colab CLI is installed
# with it too), otherwise with Python's `build` module.
if command -v uv >/dev/null 2>&1; then
    BUILD_WITH="uv"
elif "$PYTHON_BIN" -m build --version >/dev/null 2>&1; then
    BUILD_WITH="build"
else
    echo "Error: neither uv nor Python's 'build' module is available. Install one: pip install build" >&2
    exit 1
fi

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/../.." && pwd)"
SESSION_NAME="reapoch-check"
DATE_TAG="$(date +%Y%m%d-%H%M%S)"
OUT_ZIP="./remote-check-results-${DATE_TAG}.zip"
OUT_DIR="./remote-check-results-${DATE_TAG}"

TMP_DIR="$(mktemp -d)"
SESSION_ACTIVE=0
NEW_SUCCEEDED=0
FOLLOW_PID=""
FOLLOW_LOG="./remote-check-results-${DATE_TAG}-follow.log"
FOLLOWED=0
PULLED=0

cleanup() {
    local status=$?
    set +e
    if [[ -n "$FOLLOW_PID" ]]; then
        kill -TERM "$FOLLOW_PID" 2>/dev/null
        wait "$FOLLOW_PID" 2>/dev/null
    fi
    if [[ "$SESSION_ACTIVE" -eq 1 ]]; then
        echo "Stopping Colab session '$SESSION_NAME'..."
        if colab stop -s "$SESSION_NAME"; then
            echo "Confirmed: Colab session '$SESSION_NAME' stopped and GPU runtime released."
        elif [[ "$NEW_SUCCEEDED" -eq 1 ]]; then
            echo "WARNING: failed to stop session '$SESSION_NAME'; run 'colab stop -s $SESSION_NAME' manually." >&2
        fi
    fi
    rm -rf "$TMP_DIR"
    return "$status"
}

trap cleanup EXIT
trap 'exit 130' INT
trap 'exit 143' TERM

DIST_DIR="$TMP_DIR/dist"
mkdir -p "$DIST_DIR"

echo "Building wheel into temporary staging directory..."
if [[ "$BUILD_WITH" == "uv" ]]; then
    uv build --wheel --out-dir "$DIST_DIR" "$REPO_ROOT"
else
    "$PYTHON_BIN" -m build --wheel --outdir "$DIST_DIR" "$REPO_ROOT"
fi

WHEEL_PATH="$(ls -1 "$DIST_DIR"/*.whl | head -n 1)"
if [[ -z "$WHEEL_PATH" || ! -f "$WHEEL_PATH" ]]; then
    echo "Error: wheel build produced no .whl file in $DIST_DIR" >&2
    exit 1
fi
WHEEL_NAME="$(basename "$WHEEL_PATH")"

echo "Packing examples/ into examples.zip..."
"$PYTHON_BIN" - "$REPO_ROOT/examples" "$TMP_DIR/examples.zip" <<'PY'
from pathlib import Path
import sys
import zipfile

src_dir = Path(sys.argv[1])
out_zip = Path(sys.argv[2])
repo_root = src_dir.parent

with zipfile.ZipFile(out_zip, "w", compression=zipfile.ZIP_DEFLATED) as zf:
    for path in sorted(src_dir.rglob("*")):
        if not path.is_file():
            continue
        if "__pycache__" in path.parts or path.suffix == ".pyc" or path.name == ".DS_Store":
            continue
        zf.write(path, arcname=path.relative_to(repo_root).as_posix())
PY

echo "Writing remote job configuration..."
"$PYTHON_BIN" - "$TMP_DIR/config.json" "$WHEEL_NAME" "$QUICK" <<'PY'
import json
import sys

out_path, wheel_name, quick_str = sys.argv[1], sys.argv[2], sys.argv[3]
cfg = {
    "work": "/content/reapoch_check/work",
    "out": "/content/reapoch_check/results.zip",
    "wheel": f"/content/reapoch_check/{wheel_name}",
    "examples_zip": "/content/reapoch_check/examples.zip",
    "backend": "cuda",
    "quick": quick_str == "true",
}
with open(out_path, "w", encoding="utf-8") as handle:
    json.dump(cfg, handle, indent=2)
    handle.write("\n")
PY

echo "Starting Colab session '$SESSION_NAME' (GPU: $GPU)..."
SESSION_ACTIVE=1
colab new -s "$SESSION_NAME" --gpu "$GPU"
NEW_SUCCEEDED=1

echo "Preparing /content/reapoch_check directory on Colab..."
printf 'import os; os.makedirs("/content/reapoch_check", exist_ok=True)\n' \
    | colab exec -s "$SESSION_NAME"

echo "Uploading wheel, examples.zip, and config.json..."
colab upload -s "$SESSION_NAME" "$WHEEL_PATH" "/content/reapoch_check/$WHEEL_NAME"
colab upload -s "$SESSION_NAME" "$TMP_DIR/examples.zip" "/content/reapoch_check/examples.zip"
colab upload -s "$SESSION_NAME" "$TMP_DIR/config.json" "/content/reapoch_check/config.json"

# While the job runs, `tt pull --follow` copies its runs into the local store
# over `colab ssh`, so they show in the local dashboard as they train.
TT_CMD=()
if command -v tt >/dev/null 2>&1; then
    TT_CMD=(tt)
elif command -v pixi >/dev/null 2>&1 && [[ -f "$REPO_ROOT/pixi.toml" ]]; then
    TT_CMD=(pixi run --manifest-path "$REPO_ROOT/pixi.toml" tt)
fi
FOLLOW_URL="colab://$SESSION_NAME/content/reapoch_check/work/tt_home"
if [[ -n "$IDENTITY" ]]; then
    FOLLOW_URL="$FOLLOW_URL?identity=$("$PYTHON_BIN" -c 'import sys, urllib.parse; print(urllib.parse.quote(sys.argv[1]))' "$IDENTITY")"
fi
if [[ "$FOLLOW" == "true" && ${#TT_CMD[@]} -gt 0 ]]; then
    echo "Following the runs into the local store as they train (log: $FOLLOW_LOG)..."
    "${TT_CMD[@]}" pull "$FOLLOW_URL" --follow --interval 15 >"$FOLLOW_LOG" 2>&1 &
    FOLLOW_PID=$!
    FOLLOWED=1
elif [[ "$FOLLOW" == "true" ]]; then
    echo "No 'tt' found here, so the runs are not followed; import the bundles afterwards."
fi

echo "Running remote verification job..."
JOB_RC=0
colab exec -s "$SESSION_NAME" --timeout 0 -f "$SCRIPT_DIR/job.py" || JOB_RC=$?

if [[ -n "$FOLLOW_PID" ]]; then
    kill -TERM "$FOLLOW_PID" 2>/dev/null || true
    wait "$FOLLOW_PID" 2>/dev/null || true
    FOLLOW_PID=""
    echo "Pulling the runs' final state..."
    if "${TT_CMD[@]}" pull "$FOLLOW_URL" >>"$FOLLOW_LOG" 2>&1; then
        PULLED=1
    else
        echo "Warning: the final pull failed; see $FOLLOW_LOG. Import the bundles instead." >&2
    fi
fi

echo "Downloading results archive to $OUT_ZIP..."
DL_RC=0
colab download -s "$SESSION_NAME" "/content/reapoch_check/results.zip" "$OUT_ZIP" || DL_RC=$?

if [[ "$DL_RC" -eq 0 && -f "$OUT_ZIP" ]]; then
    cat <<EOF

Results saved to $OUT_ZIP

EOF
    if [[ "$PULLED" -eq 1 ]]; then
        cat <<EOF
The runs are already in your local store, pulled from the session ('tt ls' marks them
@colab); importing the bundles is not needed. To compare them:
  tt compare cuda-seed0 cuda-seed1 cuda-seed2    # with --quick there is only cuda-seed0
EOF
    else
        # A follower that ran has put some of the runs in the store already, and a plain
        # import refuses a run that is there: --force replaces those partial copies.
        IMPORT="tt import"
        [[ "$FOLLOWED" -eq 1 ]] && IMPORT="tt import --force"
        cat <<EOF
Next commands to unpack, import bundles, and compare locally:
  unzip $OUT_ZIP -d $OUT_DIR
  for b in $OUT_DIR/bundles/*.ttrun.zip; do $IMPORT "\$b"; done
  tt compare cuda-seed0 cuda-seed1 cuda-seed2    # with --quick there is only cuda-seed0
EOF
    fi
else
    echo "Warning: could not download /content/reapoch_check/results.zip (exit $DL_RC)." >&2
fi

# `colab exec` can end with 0 for a job that failed: job.py ends by raising SystemExit in the
# kernel, which the tool does not pass on. The job's own summary therefore has the last word,
# and an archive without one is not taken for a success.
if [[ "$JOB_RC" -eq 0 && "$DL_RC" -eq 0 ]]; then
    "$PYTHON_BIN" - "$OUT_ZIP" <<'PY' || JOB_RC=1
import json
import sys
import zipfile

try:
    with zipfile.ZipFile(sys.argv[1]) as archive:
        summary = json.loads(archive.read("summary.json"))
    failed = [str(s.get("name")) for s in summary.get("steps") or [] if not s.get("passed")]
    passed = bool(summary.get("passed"))
except (OSError, KeyError, ValueError, AttributeError, zipfile.BadZipFile) as error:
    sys.exit(f"Error: no readable summary in the results archive ({error}); not a success.")
if not passed:
    sys.exit("Error: the check failed on Colab" + (f": {', '.join(failed)}" if failed else "") + ".")
PY
fi

if [[ "$JOB_RC" -ne 0 ]]; then
    exit "$JOB_RC"
fi
if [[ "$DL_RC" -ne 0 ]]; then
    exit "$DL_RC"
fi
