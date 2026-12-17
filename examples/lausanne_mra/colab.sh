#!/usr/bin/env bash
# Train the Lausanne TOF-MRA example on a Google Colab GPU and follow it from here.
# Linux or macOS (Google's colab CLI does not run on native Windows).
#
# It builds Reapoch's wheel, starts a Colab session, sends the wheel and this example, runs
# job.py there (prepare.py, then train.py under `tt run`), pulls the runs into the local store
# while they train, brings the results home, and always stops the session at the end, also
# after a failure or Ctrl+C. It reads, stores and sends no credential: the colab CLI holds its
# own sign-in, and `colab ssh` (which the live pull uses) its own key, or the key file named
# with --identity, whose path alone is passed on to `tt pull`.
#
# With --score FILE nothing is trained: the saved weights in FILE are sent too, with their
# SHA-256, and job.py runs score.py on them over the whole validation and test scans, once for
# each way of combining the sliding windows. job.py looks at the file before it fetches any
# data, so that a wrong or damaged one does not cost the download.

set -euo pipefail

GPU="T4"
QUICK="false"
FOLLOW="true"
SEEDS="0"
SEEDS_GIVEN="false"
EPOCHS=""
SCORE=""
SCORE_GIVEN="false"
IDENTITY="${REAPOCH_COLAB_KEY:-}"
# Seconds without a line from the job before its connection is taken for lost.
SILENCE_LIMIT="${REAPOCH_JOB_SILENCE:-300}"
# How many times the final pull is tried, and the seconds between two tries: Colab lets one
# `colab ssh` at a time into a session and can go on refusing the next for a while after the
# follower's last one has closed.
PULL_ATTEMPTS="${REAPOCH_PULL_ATTEMPTS:-5}"
PULL_PAUSE="${REAPOCH_PULL_PAUSE:-15}"
# Seconds the follower has to end once it is asked to, and then what it started likewise.
FOLLOW_GRACE=5

usage() {
    cat <<'EOF'
Usage: colab.sh [--gpu NAME] [--quick] [--seeds LIST] [--epochs N] [--no-follow]
                [--identity KEY]
       colab.sh --score FILE [--gpu NAME] [--quick] [--no-follow] [--identity KEY]

Options:
  --gpu NAME      Colab GPU runtime: T4, L4, G4, A100 or H100 (default: T4)
  --quick         A few subjects and two epochs, to see the whole path work
                  (with --score: a few subjects' scans, scored)
  --seeds LIST    Seeds to train, comma-separated (default: 0), e.g. 0,1,2
  --epochs N      Epochs per run (default: 40, or 2 with --quick)
  --score FILE    Train nothing: score the saved weights in FILE (a checkpoint of an
                  earlier run) again on the whole validation and test scans, with each
                  way of combining the windows. Not with --seeds or --epochs. When FILE
                  lies in the checkpoints folder of a run in a store, the run's id is
                  sent with it
  --no-follow     Do not pull the runs into the local store while the job runs
  --identity KEY  SSH key file for `colab ssh`, which the live pull uses
                  (default: $REAPOCH_COLAB_KEY, else colab's own default key)
  -h, --help      Show this help and exit
EOF
}

needs_value() {
    if [[ $# -lt 2 || -z "$2" ]]; then
        echo "Error: $1 requires a value" >&2
        exit 2
    fi
}

while [[ $# -gt 0 ]]; do
    case "$1" in
        --gpu) needs_value "$@"; GPU="$2"; shift 2 ;;
        --gpu=*) GPU="${1#--gpu=}"; shift ;;
        --quick) QUICK="true"; shift ;;
        --seeds) needs_value "$@"; SEEDS="$2"; SEEDS_GIVEN="true"; shift 2 ;;
        --seeds=*) SEEDS="${1#--seeds=}"; SEEDS_GIVEN="true"; shift ;;
        --score) needs_value "$@"; SCORE="$2"; SCORE_GIVEN="true"; shift 2 ;;
        --score=*) SCORE="${1#--score=}"; SCORE_GIVEN="true"; shift ;;
        --epochs) needs_value "$@"; EPOCHS="$2"; shift 2 ;;
        --epochs=*) EPOCHS="${1#--epochs=}"; shift ;;
        --no-follow) FOLLOW="false"; shift ;;
        --identity) needs_value "$@"; IDENTITY="$2"; shift 2 ;;
        --identity=*) IDENTITY="${1#--identity=}"; shift ;;
        -h|--help) usage; exit 0 ;;
        *) echo "Error: unknown argument: $1" >&2; usage >&2; exit 2 ;;
    esac
done

if [[ ! "$SEEDS" =~ ^[0-9]+(,[0-9]+)*$ ]]; then
    echo "Error: --seeds takes numbers separated by commas, e.g. 0,1,2" >&2
    exit 2
fi
if [[ -n "$EPOCHS" && ! "$EPOCHS" =~ ^[1-9][0-9]*$ ]]; then
    echo "Error: --epochs takes a positive whole number" >&2
    exit 2
fi
if [[ -z "$GPU" ]]; then
    echo "Error: --gpu needs a name" >&2
    exit 2
fi
# Checked here, before anything is built or started: a mistyped path must not cost a session.
SOURCE_RUN=""
if [[ "$SCORE_GIVEN" == "true" ]]; then
    if [[ "$SEEDS_GIVEN" == "true" || -n "$EPOCHS" ]]; then
        echo "Error: --score trains nothing, so it takes neither --seeds nor --epochs" >&2
        exit 2
    fi
    if [[ ! -f "$SCORE" || ! -r "$SCORE" ]]; then
        echo "Error: --score needs a readable file of saved weights: $SCORE" >&2
        exit 2
    fi
    # A checkpoint in a run's own folder says which run it came from. Only that folder's name
    # is sent, and only if it has the shape of the tracker's own ids (`_RUN_ID` in
    # src/training_tracker/store/layout.py): any other folder above `checkpoints` was named
    # by a person, or is the `run` of an unzipped bundle, and stays on this machine with the
    # rest of the path.
    SCORE_DIR="$(CDPATH='' cd -- "$(dirname -- "$SCORE")" && pwd -P)"
    # Absolute from here on, so that a name starting with a dash is not read as an option.
    SCORE="$SCORE_DIR/$(basename -- "$SCORE")"
    if [[ "$(basename -- "$SCORE_DIR")" == "checkpoints" ]]; then
        SOURCE_RUN="$(basename -- "$(dirname -- "$SCORE_DIR")")"
        # In the C locale: elsewhere a range such as 0-9 also takes digits of other scripts.
        (LC_ALL=C; [[ "$SOURCE_RUN" =~ ^[0-9]{8}-[0-9]{6}-[0-9a-z]{4}(-[0-9]+)?$ ]]) \
            || SOURCE_RUN=""
    fi
fi
if [[ ! "$SILENCE_LIMIT" =~ ^[1-9][0-9]*$ ]]; then
    echo "Error: REAPOCH_JOB_SILENCE takes a positive whole number of seconds" >&2
    exit 2
fi
if [[ ! "$PULL_ATTEMPTS" =~ ^[1-9][0-9]*$ ]]; then
    echo "Error: REAPOCH_PULL_ATTEMPTS takes a positive whole number of attempts" >&2
    exit 2
fi
if [[ ! "$PULL_PAUSE" =~ ^[1-9][0-9]*$ ]]; then
    echo "Error: REAPOCH_PULL_PAUSE takes a positive whole number of seconds" >&2
    exit 2
fi

if ! command -v colab >/dev/null 2>&1; then
    cat >&2 <<'EOF'
Error: 'colab' command not found on PATH.
Install Google's Colab CLI on Linux or macOS with:
  uv tool install google-colab-cli
then sign in once with 'colab sessions' before running this script.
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

if command -v uv >/dev/null 2>&1; then
    BUILD_WITH="uv"
elif "$PYTHON_BIN" -m build --version >/dev/null 2>&1; then
    BUILD_WITH="build"
else
    echo "Error: neither uv nor Python's 'build' module is available (pip install build)." >&2
    exit 1
fi

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/../.." && pwd)"

# The build itself can change the tree, so take the reading before it starts.
GIT_COMMIT=""
GIT_DIRTY=""
if GIT_ROOT="$(git -C "$REPO_ROOT" rev-parse --show-toplevel 2>/dev/null)" &&
    [[ -n "$GIT_ROOT" ]] &&
    GIT_ROOT="$(cd -- "$GIT_ROOT" 2>/dev/null && pwd -P)" &&
    [[ "$GIT_ROOT" == "$(cd -- "$REPO_ROOT" && pwd -P)" ]] &&
    GIT_COMMIT="$(git -C "$REPO_ROOT" rev-parse --verify HEAD 2>/dev/null)" &&
    [[ "$GIT_COMMIT" =~ ^([0-9a-f]{40}|[0-9a-f]{64})$ ]] &&
    GIT_STATUS="$(GIT_OPTIONAL_LOCKS=0 git -C "$REPO_ROOT" -c core.fsmonitor=false \
        status --porcelain --untracked-files=normal 2>/dev/null)"; then
    GIT_DIRTY="false"
    [[ -z "$GIT_STATUS" ]] || GIT_DIRTY="true"
fi

SESSION_NAME="reapoch-lausanne"
REMOTE="/content/lausanne"
DATE_TAG="$(date +%Y%m%d-%H%M%S)"
OUT_ZIP="./lausanne-results-${DATE_TAG}.zip"
OUT_DIR="./lausanne-results-${DATE_TAG}"
FOLLOW_LOG="./lausanne-results-${DATE_TAG}-follow.log"

TMP_DIR="$(mktemp -d)"
SESSION_ACTIVE=0
NEW_SUCCEEDED=0
FOLLOW_PID=""
JOB_PID=""
PULLED=0
PULL_FAILED=0

# Whether the process "$2", or with a leading dash every process of that group, has ended
# within "$1" seconds.
ended_within() {
    local deadline=$((SECONDS + $1))
    while kill -0 -- "$2" 2>/dev/null; do
        ((SECONDS < deadline)) || return 1
        # A whole second where `sleep` takes no fractions.
        sleep 0.2 2>/dev/null || sleep 1
    done
}

# End the follower and whatever it started, in a bounded time. `colab ssh` lets one connection
# at a time into a session, so a process the follower leaves behind can shut the final pull
# out. The follower is asked first and alone: `tt pull --follow` answers TERM by finishing
# the pull it is in, and its connection then closes as it does after every pull. Only what is
# still there afterwards, in the process group the follower was started in, is stopped by
# force, and the follower's log says what that was.
stop_follower() {
    [[ -n "$FOLLOW_PID" ]] || return 0
    local pid="$FOLLOW_PID"
    kill -TERM "$pid" 2>/dev/null || true
    ended_within "$FOLLOW_GRACE" "$pid" ||
        echo "[launcher] the follower had not ended $FOLLOW_GRACE s after it was asked to" \
            >>"$FOLLOW_LOG" || true
    if kill -0 -- "-$pid" 2>/dev/null; then
        {
            echo "[launcher] still running of what the follower started, and stopped now:"
            # The command lines through ps: pgrep's own option for them differs by system.
            ps -o pid= -o args= -p "$(pgrep -g "$pid" | paste -sd, -)"
        } >>"$FOLLOW_LOG" 2>/dev/null || true
        # Waited for after KILL too: a killed process is there until it has been collected.
        local signal
        for signal in TERM KILL; do
            kill "-$signal" -- "-$pid" 2>/dev/null || true
            if ended_within "$FOLLOW_GRACE" "-$pid"; then break; fi
        done
    fi
    # Where the follower has no group of its own the stage above found nothing to kill, and
    # the wait below would never end.
    if kill -0 "$pid" 2>/dev/null; then kill -KILL "$pid" 2>/dev/null || true; fi
    # Collected quietly: the shell would otherwise report a killed follower on the terminal.
    wait "$pid" 2>/dev/null || true
    FOLLOW_PID=""
}

cleanup() {
    local status=$?
    # Once the tidying up has begun nothing may cut it short: a second Ctrl+C would
    # otherwise leave the session running and the follower with it.
    trap '' INT TERM HUP
    set +e
    if [[ -n "$JOB_PID" ]]; then
        kill -TERM "$JOB_PID" 2>/dev/null
        wait "$JOB_PID" 2>/dev/null
    fi
    stop_follower
    if [[ "$SESSION_ACTIVE" -eq 1 ]]; then
        echo "Stopping Colab session '$SESSION_NAME'..."
        if colab stop -s "$SESSION_NAME"; then
            echo "Confirmed: session '$SESSION_NAME' stopped and its GPU runtime released."
        elif [[ "$NEW_SUCCEEDED" -eq 1 ]]; then
            echo "WARNING: could not stop '$SESSION_NAME'; run 'colab stop -s $SESSION_NAME'." >&2
        fi
    fi
    rm -rf "$TMP_DIR"
    return "$status"
}

trap cleanup EXIT
trap 'exit 130' INT
trap 'exit 143' TERM

echo "Building the wheel..."
mkdir -p "$TMP_DIR/dist"
if [[ "$BUILD_WITH" == "uv" ]]; then
    uv build --wheel --out-dir "$TMP_DIR/dist" "$REPO_ROOT"
else
    "$PYTHON_BIN" -m build --wheel --outdir "$TMP_DIR/dist" "$REPO_ROOT"
fi
WHEEL_PATH="$(ls -1 "$TMP_DIR"/dist/*.whl 2>/dev/null | head -n 1 || true)"
if [[ -z "$WHEEL_PATH" || ! -f "$WHEEL_PATH" ]]; then
    echo "Error: the wheel build produced no .whl file" >&2
    exit 1
fi
WHEEL_NAME="$(basename "$WHEEL_PATH")"

# Only the example's own source and text go: data, weights or outputs left in the folder
# would otherwise be uploaded with it.
echo "Packing examples/lausanne_mra..."
"$PYTHON_BIN" - "$REPO_ROOT" "$TMP_DIR/example.zip" <<'PY'
import sys
import zipfile
from pathlib import Path

root, out = Path(sys.argv[1]), Path(sys.argv[2])
folder = root / "examples" / "lausanne_mra"
with zipfile.ZipFile(out, "w", compression=zipfile.ZIP_DEFLATED) as archive:
    for path in sorted(folder.iterdir()):
        if path.is_file() and path.suffix in (".py", ".md", ".sh"):
            archive.write(path, arcname=path.relative_to(root).as_posix())
PY

"$PYTHON_BIN" - "$TMP_DIR/config.json" "$REMOTE" "$WHEEL_NAME" "$QUICK" "$SEEDS" "$EPOCHS" \
    "$GIT_COMMIT" "$GIT_DIRTY" "$SOURCE_RUN" "$SCORE" <<'PY'
import hashlib
import json
import sys

out, remote, wheel, quick, seeds, epochs, commit, dirty, source_run, score = sys.argv[1:]
settings = {
    "root": remote,
    "wheel": f"{remote}/{wheel}",
    "example_zip": f"{remote}/example.zip",
    "backend": "cuda",
    "quick": quick == "true",
    "seeds": [int(s) for s in seeds.split(",")],
}
if epochs:
    settings["epochs"] = int(epochs)
if dirty:
    settings.update(git_commit=commit, git_dirty=dirty == "true")
if score:
    # Hashed here, before the session exists: job.py compares it with what the upload
    # brought, and stops before the download if the two differ.
    digest = hashlib.sha256()
    with open(score, "rb") as handle:
        while block := handle.read(1 << 22):
            digest.update(block)
    settings["score"] = {
        # Where the weights will lie on the remote machine, not where they lie here.
        "weights": f"{remote}/weights.pt",
        "source_run": source_run,
        "sha256": digest.hexdigest(),
    }
with open(out, "w", encoding="utf-8") as handle:
    json.dump(settings, handle, indent=2)
    handle.write("\n")
PY

echo "Starting Colab session '$SESSION_NAME' (GPU: $GPU)..."
# Set before the call, so that a session half made by a failed call is still stopped.
SESSION_ACTIVE=1
colab new -s "$SESSION_NAME" --gpu "$GPU"
NEW_SUCCEEDED=1

printf 'import os; os.makedirs("%s", exist_ok=True)\n' "$REMOTE" | colab exec -s "$SESSION_NAME"
if [[ "$SCORE_GIVEN" == "true" ]]; then
    echo "Uploading the wheel, the example, the weights to score and the settings..."
else
    echo "Uploading the wheel, the example and the settings..."
fi
colab upload -s "$SESSION_NAME" "$WHEEL_PATH" "$REMOTE/$WHEEL_NAME"
colab upload -s "$SESSION_NAME" "$TMP_DIR/example.zip" "$REMOTE/example.zip"
if [[ "$SCORE_GIVEN" == "true" ]]; then
    colab upload -s "$SESSION_NAME" "$SCORE" "$REMOTE/weights.pt"
fi
colab upload -s "$SESSION_NAME" "$TMP_DIR/config.json" "$REMOTE/config.json"

TT_CMD=()
if command -v tt >/dev/null 2>&1; then
    TT_CMD=(tt)
elif command -v pixi >/dev/null 2>&1 && [[ -f "$REPO_ROOT/pixi.toml" ]]; then
    TT_CMD=(pixi run --manifest-path "$REPO_ROOT/pixi.toml" tt)
fi
FOLLOW_URL="colab://$SESSION_NAME$REMOTE/work/tt_home"
if [[ -n "$IDENTITY" ]]; then
    # Quoted as the kit's driver does, so a path with spaces or '&' stays one query value.
    QUOTED="$("$PYTHON_BIN" -c \
        'import sys, urllib.parse; print(urllib.parse.quote(sys.argv[1]))' "$IDENTITY")"
    FOLLOW_URL="$FOLLOW_URL?identity=$QUOTED"
fi
if [[ "$FOLLOW" == "true" && ${#TT_CMD[@]} -gt 0 ]]; then
    if [[ "$SCORE_GIVEN" == "true" ]]; then
        echo "Following the runs into the local store as they are scored (log: $FOLLOW_LOG)..."
    else
        echo "Following the runs into the local store as they train (log: $FOLLOW_LOG)..."
    fi
    # Under job control a background job leads a process group of its own, which is what lets
    # stop_follower reach everything the follower started. It also leaves the job the
    # terminal as its input, which a background job must not read: hence /dev/null.
    set -m
    "${TT_CMD[@]}" pull "$FOLLOW_URL" --follow --interval 15 </dev/null >"$FOLLOW_LOG" 2>&1 &
    FOLLOW_PID=$!
    set +m
elif [[ "$FOLLOW" == "true" ]]; then
    echo "No 'tt' here, so the runs are not followed; import the bundles afterwards."
fi

if [[ "$SCORE_GIVEN" == "true" ]]; then
    echo "Running the job (download, whole scans, scoring; this takes a while)..."
else
    echo "Running the job (download, patches, training; this takes a while)..."
fi
JOB_RC=0
JOB_LOG="$TMP_DIR/job.log"
: >"$JOB_LOG"
SHOWN=0

# Print what the job has written since the last call, each byte once.
show_new() {
    local size
    size=$(($(wc -c <"$JOB_LOG")))
    if ((size > SHOWN)); then
        tail -c "+$((SHOWN + 1))" "$JOB_LOG" | head -c "$((size - SHOWN))"
        SHOWN=$size
        return 0
    fi
    return 1
}

# In the background and through a file, so that this script and not `colab exec` decides when
# to stop waiting: the tool can lose its connection, say so, and then never exit, with the
# paid runtime open all the while. job.py prints a line at least every 15 s while a step
# runs, so a long silence means that nothing is coming any more.
colab exec -s "$SESSION_NAME" --timeout 0 -f "$SCRIPT_DIR/job.py" >"$JOB_LOG" 2>&1 &
JOB_PID=$!
STALLED=0
LAST_LINE=$SECONDS
while kill -0 "$JOB_PID" 2>/dev/null; do
    sleep 1
    if show_new; then
        LAST_LINE=$SECONDS
    elif ((SECONDS - LAST_LINE >= SILENCE_LIMIT)); then
        STALLED=1
        kill -TERM "$JOB_PID" 2>/dev/null || true
        for _ in 1 2 3 4 5 6 7 8 9 10; do
            kill -0 "$JOB_PID" 2>/dev/null || break
            sleep 1
        done
        kill -KILL "$JOB_PID" 2>/dev/null || true
        break
    fi
done
wait "$JOB_PID" || JOB_RC=$?
JOB_PID=""
show_new || true
if [[ "$STALLED" -eq 1 ]]; then
    echo >&2
    echo "Error: no output from the job for $SILENCE_LIMIT s; its connection is taken for lost." >&2
    echo "What reached this machine is kept, and the session is stopped." >&2
    JOB_RC=1
fi

if [[ -n "$FOLLOW_PID" ]]; then
    stop_follower
    echo "Pulling the runs' final state, with their checkpoints..."
    # Only here, not while following: each epoch's file would be copied and then dropped.
    # After the session is stopped the weights are nowhere else.
    PULL_OUT="$TMP_DIR/pull.out"
    ATTEMPT=1
    SPENT=0
    while true; do
        PULL_RC=0
        BEGAN=$SECONDS
        "${TT_CMD[@]}" pull "$FOLLOW_URL" --checkpoints >"$PULL_OUT" 2>&1 || PULL_RC=$?
        SPENT=$((SPENT + SECONDS - BEGAN))
        cat "$PULL_OUT" >>"$FOLLOW_LOG" || true
        if [[ "$PULL_RC" -eq 0 ]]; then
            PULLED=1
            break
        fi
        # The reason is the last thing a failed pull says.
        WHY="$(awk 'NF { last = $0 } END { print last }' "$PULL_OUT")"
        WHY="${WHY:-exit code $PULL_RC and no message}"
        # A refusal comes at once. A pull that is slow to fail has lost its connection, and
        # trying that again would keep the paid runtime open for as long each time: so the
        # failed attempts together get no longer than attempts times the pause.
        if ((ATTEMPT >= PULL_ATTEMPTS || SPENT >= PULL_ATTEMPTS * PULL_PAUSE)); then
            PULL_FAILED=1
            echo "Warning: the final pull failed $ATTEMPT time(s), the last with: $WHY" >&2
            ((ATTEMPT >= PULL_ATTEMPTS)) ||
                echo "It took $SPENT s to fail, too long to be tried again." >&2
            echo "See $FOLLOW_LOG. The runs also come home as bundles, in the results archive." >&2
            break
        fi
        ATTEMPT=$((ATTEMPT + 1))
        echo "The final pull failed: $WHY" >&2
        echo "Trying again in $PULL_PAUSE s (attempt $ATTEMPT of $PULL_ATTEMPTS)..." >&2
        sleep "$PULL_PAUSE"
    done
fi

echo "Downloading the results archive to $OUT_ZIP..."
DL_RC=0
colab download -s "$SESSION_NAME" "$REMOTE/results.zip" "$OUT_ZIP" || DL_RC=$?

if [[ "$SCORE_GIVEN" == "true" ]]; then
    # One run for each aggregate job.py scores with when the settings name none, by the names
    # job.py's score_name gives them: a quick pass's are not a full pass's.
    PASS=""
    [[ "$QUICK" != "true" ]] || PASS="quick-"
    RUNS="lausanne-score-${PASS}mean lausanne-score-${PASS}centre "
else
    RUNS="$(printf 'lausanne-seed%s ' ${SEEDS//,/ })"
fi
if [[ "$DL_RC" -eq 0 && -f "$OUT_ZIP" ]]; then
    echo
    echo "Results saved to $OUT_ZIP"
    if [[ "$PULLED" -eq 1 ]]; then
        echo "The runs are in your local store already ('tt ls' marks them @colab):"
        echo "  tt compare $RUNS"
    elif [[ "$PULL_FAILED" -eq 1 ]]; then
        # What the follower pulled before is in the store under the runs' own ids, and a
        # plain `tt import` refuses a run whose id is there already.
        echo "Any copy of these runs in your local store is incomplete: the final pull"
        echo "failed, so their checkpoints were not copied and a run may lack its last"
        echo "results ('tt ls' can show it as stale). The bundles hold the runs whole; with"
        echo "--force each takes the place of the incomplete copy, which goes to the trash:"
        echo "  unzip $OUT_ZIP -d $OUT_DIR"
        echo "  for b in $OUT_DIR/bundles/*.ttrun.zip; do tt import --force \"\$b\"; done"
        echo "  tt compare $RUNS"
    else
        echo "To bring the runs into your local store:"
        echo "  unzip $OUT_ZIP -d $OUT_DIR"
        echo "  for b in $OUT_DIR/bundles/*.ttrun.zip; do tt import \"\$b\"; done"
        echo "  tt compare $RUNS"
    fi
else
    echo "Warning: could not download $REMOTE/results.zip (exit $DL_RC)." >&2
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
    steps = [s for s in summary.get("steps") or [] if not s.get("passed")]
    passed = bool(summary.get("passed"))
except (OSError, KeyError, ValueError, AttributeError, zipfile.BadZipFile) as error:
    sys.exit(f"Error: no readable summary in the results archive ({error}); not a success.")
if not passed:
    names = ", ".join(str(s.get("name")) for s in steps)
    sys.exit("Error: the job failed on Colab" + (f": {names}" if names else "") + ".")
PY
fi

if [[ "$JOB_RC" -ne 0 ]]; then
    exit "$JOB_RC"
fi
exit "$DL_RC"
