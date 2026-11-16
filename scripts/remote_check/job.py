"""Remote GPU verification runner for Reapoch.

Runs end-to-end checks on a target machine using Python 3.11+ standard library
only and packs all outputs into a single results archive. Safe to invoke via
``python job.py --config FILE``, IPython ``%run``, or ``colab exec -f``.
"""

from __future__ import annotations

import builtins
import json
import os
import platform
import queue
import shutil
import signal
import subprocess
import sys
import threading
import time
import zipfile
from collections import deque
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

DEFAULT_CONFIG_PATH = "/content/reapoch_check/config.json"
DEFAULT_WORK_DIR = "/content/reapoch_check/work"
DEFAULT_OUT_ZIP = "/content/reapoch_check/results.zip"
HEARTBEAT_INTERVAL_S = 15.0
TAIL_LINE_LIMIT = 40
STOP_CHECK_EPOCHS = 200
STOP_CKPT_WAIT_S = 180.0
STOP_EXIT_WAIT_S = 90.0

NVML_TOLERANCES: tuple[tuple[str, int, str, float, str], ...] = (
    ("utilization.gpu", 0, "gpu/util", 15.0, "points"),
    ("memory.used", 1, "gpu/vram_used_mb", 64.0, "MB"),
    ("memory.total", 2, "gpu/vram_total_mb", 64.0, "MB"),
    ("temperature.gpu", 3, "gpu/temp_c", 3.0, "C"),
    ("power.draw", 4, "gpu/power_w", 15.0, "W"),
    ("fan.speed", 5, "gpu/fan_pct", 15.0, "points"),
)


class StepFailure(RuntimeError):
    """Raised when a verification step fails."""

    def __init__(
        self,
        message: str,
        *,
        exit_code: int | None = None,
        tail: list[str] | None = None,
    ) -> None:
        super().__init__(message)
        self.exit_code = exit_code
        self.tail = tail or []


@dataclass
class StepRecord:
    """Recorded outcome for one verification step."""

    name: str
    passed: bool
    skipped: bool = False
    duration_s: float = 0.0
    exit_code: int | None = None
    failure: str | None = None
    tail: list[str] = field(default_factory=list)
    detail: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "passed": self.passed,
            "skipped": self.skipped,
            "duration_s": round(self.duration_s, 3),
            "exit_code": self.exit_code,
            "failure": self.failure,
            "tail": self.tail,
            "detail": self.detail,
        }


@dataclass
class CheckConfig:
    """Resolved settings for the verification run."""

    work: Path
    out: Path
    wheel: str | None
    examples_zip: str | None
    backend: str
    quick: bool
    seeds: list[int]
    epochs: int
    base: int
    config_source: str


def _log(msg: str) -> None:
    stamp = datetime.now(UTC).strftime("%H:%M:%S")
    print(f"[{stamp}] {msg}", flush=True)


def _in_ipython() -> bool:
    return hasattr(builtins, "__IPYTHON__") or "ipykernel" in sys.modules


def _python_exe() -> str:
    if sys.executable:
        return sys.executable
    return shutil.which("python3") or shutil.which("python") or "python3"


def _parse_cli_args(argv: list[str]) -> tuple[str | None, bool]:
    """Scan argv for --config and --help while ignoring unrelated kernel args."""
    config_arg: str | None = None
    wants_help = False
    idx = 0
    while idx < len(argv):
        token = argv[idx]
        if token in ("-h", "--help") and not _in_ipython():
            wants_help = True
        elif token == "--config":
            if idx + 1 >= len(argv):
                raise ValueError("--config requires a file path")
            config_arg = argv[idx + 1]
            idx += 1
        elif token.startswith("--config="):
            config_arg = token.split("=", 1)[1]
            if not config_arg:
                raise ValueError("--config= requires a non-empty file path")
        idx += 1
    return config_arg, wants_help


def _load_config(cli_config: str | None) -> CheckConfig:
    env_config = os.environ.get("REAPOCH_CHECK_CONFIG") or None
    explicit_path = cli_config or env_config
    chosen = Path(explicit_path or DEFAULT_CONFIG_PATH)

    raw: dict[str, Any] = {}
    if chosen.is_file():
        data = json.loads(chosen.read_text(encoding="utf-8"))
        if not isinstance(data, dict):
            raise ValueError(f"config file must contain a JSON object: {chosen}")
        raw = data
        source = str(chosen)
    elif explicit_path is not None:
        raise FileNotFoundError(f"config file not found: {chosen}")
    else:
        source = "defaults (no config file present)"

    quick = bool(raw.get("quick", False))
    default_epochs = 2 if quick else 20
    default_base = 8 if quick else 32
    raw_seeds = raw.get("seeds")
    default_seeds = [0] if quick else [0, 1, 2]
    seeds = [int(s) for s in raw_seeds] if raw_seeds is not None else default_seeds
    if not seeds:
        raise ValueError("seeds cannot be empty")

    wheel_val = raw.get("wheel")
    examples_val = raw.get("examples_zip")
    # With no `out`, the results go beside the work folder that was asked for,
    # never to a fixed path: on a machine that is not Colab that path is
    # somewhere the reader did not choose.
    on_colab = Path("/content").is_dir()
    if raw.get("work"):
        work = Path(str(raw["work"]))
    elif on_colab:
        work = Path(DEFAULT_WORK_DIR)
    else:
        work = Path.cwd() / "reapoch_check" / "work"
    if raw.get("out"):
        out = Path(str(raw["out"]))
    elif on_colab and not raw.get("work"):
        out = Path(DEFAULT_OUT_ZIP)
    else:
        out = work.parent / "results.zip"
    return CheckConfig(
        work=work,
        out=out,
        wheel=str(wheel_val) if wheel_val else None,
        examples_zip=str(examples_val) if examples_val else None,
        backend=str(raw.get("backend") or "cuda"),
        quick=quick,
        seeds=seeds,
        epochs=int(raw.get("epochs", default_epochs)),
        base=int(raw.get("base", default_base)),
        config_source=source,
    )


def _stream_command(
    cmd: list[str],
    *,
    env: dict[str, str],
    cwd: Path | None = None,
    label: str = "",
    echo: bool = True,
) -> tuple[int, list[str]]:
    """Run a command, streaming lines and emitting heartbeats at least every 15s."""
    desc = label or " ".join(cmd)
    _log(f"$ {' '.join(cmd)}")
    proc = subprocess.Popen(
        cmd,
        cwd=str(cwd) if cwd else None,
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        encoding="utf-8",
        errors="replace",
        bufsize=1,
    )
    lines_q: queue.Queue[str | None] = queue.Queue()

    def _reader() -> None:
        assert proc.stdout is not None
        try:
            for line in proc.stdout:
                lines_q.put(line.rstrip("\r\n"))
        finally:
            lines_q.put(None)

    thread = threading.Thread(target=_reader, daemon=True)
    thread.start()

    all_lines: list[str] = []
    started = time.monotonic()
    last_printed = started
    eof = False

    while not eof:
        try:
            item = lines_q.get(timeout=HEARTBEAT_INTERVAL_S)
        except queue.Empty:
            elapsed = int(time.monotonic() - started)
            _log(f"[heartbeat {elapsed}s] still running: {desc}")
            last_printed = time.monotonic()
            continue
        if item is None:
            eof = True
        else:
            all_lines.append(item)
            if echo:
                print(item, flush=True)
                last_printed = time.monotonic()
            elif time.monotonic() - last_printed >= HEARTBEAT_INTERVAL_S:
                elapsed = int(time.monotonic() - started)
                _log(f"[heartbeat {elapsed}s] running: {desc}")
                last_printed = time.monotonic()

    rc = proc.wait()
    thread.join(timeout=2.0)
    return rc, all_lines


def _run_checked(
    cmd: list[str],
    *,
    env: dict[str, str],
    cwd: Path | None = None,
    label: str = "",
    echo: bool = True,
) -> list[str]:
    rc, lines = _stream_command(cmd, env=env, cwd=cwd, label=label, echo=echo)
    if rc != 0:
        raise StepFailure(
            f"command failed with exit code {rc}: {' '.join(cmd)}",
            exit_code=rc,
            tail=lines[-TAIL_LINE_LIMIT:],
        )
    return lines


def _tt_cmd(*args: str) -> list[str]:
    return [_python_exe(), "-m", "training_tracker.launcher.cli", *args]


def _extract_examples(zip_path: Path, dest_dir: Path) -> Path:
    if not zip_path.is_file():
        raise StepFailure(f"examples_zip not found: {zip_path}")
    dest_root = dest_dir.resolve()
    dest_root.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(zip_path, "r") as zf:
        for member in zf.infolist():
            member_path = Path(member.filename)
            if member_path.is_absolute() or ".." in member_path.parts:
                raise StepFailure(f"unsafe zip entry path: {member.filename}")
            target = (dest_root / member_path).resolve()
            if target != dest_root and dest_root not in target.parents:
                raise StepFailure(f"zip entry escapes destination: {member.filename}")
        zf.extractall(dest_root)

    for candidate in (
        dest_root / "examples" / "nuclei_unet",
        dest_root / "nuclei_unet",
    ):
        if (candidate / "train.py").is_file():
            return candidate
    raise StepFailure(f"nuclei_unet/train.py not found inside {zip_path}")


def _locate_nuclei_dir(cfg: CheckConfig) -> Path:
    if cfg.examples_zip:
        return _extract_examples(Path(cfg.examples_zip), cfg.work / "examples_src")
    candidates = [
        cfg.work / "examples_src" / "examples" / "nuclei_unet",
        cfg.work / "examples_src" / "nuclei_unet",
        cfg.work / "examples" / "nuclei_unet",
        Path("/content/reapoch_check/examples/nuclei_unet"),
        Path.cwd() / "examples" / "nuclei_unet",
    ]
    for candidate in candidates:
        if (candidate / "train.py").is_file():
            return candidate
    raise StepFailure("could not locate examples/nuclei_unet; set examples_zip in config")


def _parse_smi_float(cell: str) -> float | None:
    text = cell.strip()
    if not text or text.startswith("[") or text.upper() == "N/A":
        return None
    try:
        return float(text)
    except ValueError:
        return None


def _terminate_proc(proc: subprocess.Popen[str]) -> None:
    if proc.poll() is not None:
        return
    use_pg = hasattr(os, "killpg")
    try:
        if use_pg:
            os.killpg(proc.pid, signal.SIGTERM)
        else:
            proc.terminate()
        proc.wait(timeout=10.0)
    except (ProcessLookupError, subprocess.TimeoutExpired):
        if proc.poll() is None:
            try:
                if use_pg:
                    os.killpg(proc.pid, signal.SIGKILL)
                else:
                    proc.kill()
            except ProcessLookupError:
                pass
            proc.wait()


def _step_machine_info(results_dir: Path, env: dict[str, str]) -> tuple[str, bool]:
    chunks = [
        f"python_executable: {_python_exe()}",
        f"python_version: {sys.version.replace(chr(10), ' ')}",
        f"platform: {platform.platform()}",
        f"machine: {platform.machine()}",
        f"cpu_count: {os.cpu_count()}",
    ]

    smi = None if sys.platform == "darwin" else shutil.which("nvidia-smi")
    chunks.append("\n--- nvidia-smi ---")
    if smi:
        rc, lines = _stream_command([smi], env=env, label="nvidia-smi")
        chunks.append(f"exit_code: {rc}")
        chunks.extend(lines)
    else:
        chunks.append(
            "nvidia-smi skipped: not applicable on macOS"
            if sys.platform == "darwin"
            else "nvidia-smi not found on PATH"
        )

    torch_probe = (
        "import json\n"
        "try:\n"
        "    import torch\n"
        "    avail = bool(torch.cuda.is_available())\n"
        "    info = {\n"
        "        'installed': True,\n"
        "        'version': torch.__version__,\n"
        "        'cuda_version': torch.version.cuda,\n"
        "        'cuda_available': avail,\n"
        "        'mps_built': bool(torch.backends.mps.is_built()),\n"
        "        'mps_available': bool(torch.backends.mps.is_available()),\n"
        "        'mps_fallback_env': __import__('os').environ.get('PYTORCH_ENABLE_MPS_FALLBACK'),\n"
        "        'device_name': torch.cuda.get_device_name(0) if avail else None,\n"
        "    }\n"
        "except Exception as exc:\n"
        "    info = {'installed': False, 'error': repr(exc)}\n"
        "print(json.dumps(info, indent=2))\n"
    )
    chunks.append("\n--- torch ---")
    rc, lines = _stream_command([_python_exe(), "-c", torch_probe], env=env, label="torch check")
    chunks.extend(lines)
    if rc != 0:
        raise StepFailure(
            "child process failed while inspecting torch",
            exit_code=rc,
            tail=lines[-TAIL_LINE_LIMIT:],
        )

    out_path = results_dir / "machine.txt"
    out_path.write_text("\n".join(chunks) + "\n", encoding="utf-8")
    return f"wrote {out_path}", False


def _step_install_wheel(cfg: CheckConfig, env: dict[str, str]) -> tuple[str, bool]:
    if cfg.wheel:
        wheel_path = Path(cfg.wheel)
        if not wheel_path.is_file():
            raise StepFailure(f"configured wheel not found: {wheel_path}")
        pip_cmd = [
            _python_exe(),
            "-m",
            "pip",
            "install",
            "--no-deps",
            "--force-reinstall",
            cfg.wheel,
        ]
        _run_checked(pip_cmd, env=env, label="pip install wheel")
    else:
        _log("wheel omitted in config; assuming reapoch is already installed")

    lines = _run_checked(_tt_cmd("--version"), env=env, label="tt --version")
    version_line = lines[-1] if lines else "ok"
    return version_line, False


def _step_probes(results_dir: Path, env: dict[str, str]) -> tuple[str, bool]:
    doctor_lines = _run_checked(_tt_cmd("doctor"), env=env, label="tt doctor")
    (results_dir / "doctor.txt").write_text("\n".join(doctor_lines) + "\n", encoding="utf-8")

    probe_code = (
        "import json\n"
        "from training_tracker.probes import default_probes, sample_once\n"
        "probes = default_probes()\n"
        "try:\n"
        "    sample = sample_once(probes)\n"
        "finally:\n"
        "    for probe in probes:\n"
        "        probe.close()\n"
        "print(json.dumps(sample))\n"
    )
    sample_lines = _run_checked(
        [_python_exe(), "-c", probe_code],
        env=env,
        label="sample_once(default_probes())",
        echo=False,
    )
    nvml_sample: dict[str, float] = json.loads(sample_lines[-1]) if sample_lines else {}

    smi = None if sys.platform == "darwin" else shutil.which("nvidia-smi")
    payload: dict[str, Any] = {
        "nvml_sample": nvml_sample,
        "skipped": False,
        "skip_reason": None,
        "nvidia_smi_raw": None,
        "comparisons": [],
        "passed": True,
    }
    crosscheck_path = results_dir / "nvml_crosscheck.json"

    if not smi:
        payload["skipped"] = True
        payload["skip_reason"] = (
            "NVML is not applicable on macOS"
            if sys.platform == "darwin"
            else "nvidia-smi not found on PATH"
        )
        crosscheck_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
        _log("nvidia-smi absent; skipped NVML cross-check cleanly")
        return "doctor ok; nvml cross-check skipped (no nvidia-smi)", False

    smi_cmd = [
        smi,
        "--query-gpu=utilization.gpu,memory.used,memory.total,temperature.gpu,power.draw,fan.speed",
        "--format=csv,noheader,nounits",
    ]
    smi_rc, smi_lines = _stream_command(smi_cmd, env=env, label="nvidia-smi query")
    if smi_rc != 0:
        payload["passed"] = False
        payload["nvidia_smi_raw"] = smi_lines
        crosscheck_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
        raise StepFailure(
            f"nvidia-smi query failed with exit code {smi_rc}",
            exit_code=smi_rc,
            tail=smi_lines[-TAIL_LINE_LIMIT:],
        )

    non_empty = [line for line in smi_lines if line.strip()]
    if not non_empty:
        payload["passed"] = False
        crosscheck_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
        raise StepFailure("nvidia-smi query returned no rows")

    first_row = non_empty[0]
    payload["nvidia_smi_raw"] = first_row
    cells = [part.strip() for part in first_row.split(",")]
    if len(cells) < 6:
        payload["passed"] = False
        crosscheck_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
        raise StepFailure(f"unexpected nvidia-smi CSV column count: {first_row!r}")

    failures: list[str] = []
    compared_count = 0
    for smi_name, idx, nvml_key, tolerance, unit in NVML_TOLERANCES:
        smi_val = _parse_smi_float(cells[idx])
        nvml_raw = nvml_sample.get(nvml_key)
        nvml_val = float(nvml_raw) if nvml_raw is not None else None
        entry: dict[str, Any] = {
            "metric": smi_name,
            "nvml_key": nvml_key,
            "nvml_value": nvml_val,
            "nvidia_smi_raw": cells[idx],
            "nvidia_smi_value": smi_val,
            "tolerance": tolerance,
            "unit": unit,
            "status": "skipped",
            "diff": None,
        }
        if smi_val is not None and nvml_val is not None:
            diff = abs(nvml_val - smi_val)
            within = diff <= tolerance
            entry["diff"] = round(diff, 4)
            entry["status"] = "pass" if within else "fail"
            compared_count += 1
            if not within:
                failures.append(
                    f"{nvml_key}: nvml={nvml_val} nvidia-smi={smi_val} "
                    f"(diff={diff:.3f} > {tolerance} {unit})"
                )
        payload["comparisons"].append(entry)

    if compared_count == 0 and any(_parse_smi_float(c) is not None for c in cells):
        failures.append("nvidia-smi returned GPU values but NVML sample_once returned none")

    payload["passed"] = not failures
    crosscheck_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    if failures:
        raise StepFailure("NVML cross-check out of tolerance: " + "; ".join(failures))
    return f"doctor ok; compared {compared_count} NVML metrics", False


def _step_smoke(cfg: CheckConfig, results_dir: Path, env: dict[str, str]) -> tuple[str, bool]:
    rc, lines = _stream_command(
        _tt_cmd("doctor", "--smoke", "--backend", cfg.backend),
        env=env,
        label="tt doctor --smoke",
    )
    (results_dir / "smoke.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    if rc:
        raise StepFailure(
            f"smoke test failed ({cfg.backend})", exit_code=rc, tail=lines[-TAIL_LINE_LIMIT:]
        )
    return f"smoke test passed ({cfg.backend})", False


def _step_prepare_data(
    cfg: CheckConfig,
    nuclei_dir: Path,
    env: dict[str, str],
) -> tuple[str, bool]:
    data_dir = cfg.work / "data"
    data_dir.mkdir(parents=True, exist_ok=True)
    pt_path = data_dir / "bbbc038_256.pt"
    _run_checked(
        [_python_exe(), "prepare.py", str(data_dir), str(pt_path), "--download"],
        env=env,
        cwd=nuclei_dir,
        label="prepare.py --download",
    )
    if not pt_path.is_file():
        raise StepFailure(f"expected prepared dataset missing: {pt_path}")
    _run_checked(
        _tt_cmd("config", "set", "datasets.bbbc038", str(pt_path), "--global"),
        env=env,
        label="tt config set datasets.bbbc038",
    )
    return f"prepared and registered {pt_path}", False


def _step_benchmark_runs(
    cfg: CheckConfig,
    nuclei_dir: Path,
    env: dict[str, str],
    created_runs: list[str],
    benchmark_runs: list[str],
) -> tuple[str, bool]:
    seed_errors: list[str] = []
    last_tail: list[str] = []
    last_rc: int | None = None

    for seed in cfg.seeds:
        run_name = f"{cfg.backend}-seed{seed}"
        train_args = [
            _python_exe(),
            "train.py",
            f"seed={seed}",
            f"epochs={cfg.epochs}",
            f"base={cfg.base}",
        ]
        if cfg.quick:
            train_args.append("limit=96")
        cmd = _tt_cmd("run", "--backend", cfg.backend, "--name", run_name, "--", *train_args)
        rc, lines = _stream_command(cmd, env=env, cwd=nuclei_dir, label=run_name)
        if rc == 0:
            benchmark_runs.append(run_name)
            created_runs.append(run_name)
        else:
            last_rc = rc
            last_tail = lines[-TAIL_LINE_LIMIT:]
            seed_errors.append(f"{run_name} (exit {rc})")
            _log(f"FAIL seed run {run_name}: exit {rc}")

    if seed_errors:
        raise StepFailure(
            "benchmark run(s) failed: " + ", ".join(seed_errors),
            exit_code=last_rc,
            tail=last_tail,
        )
    return f"completed {len(benchmark_runs)} benchmark runs", False


def _query_show_json(run_ref: str, env: dict[str, str]) -> dict[str, Any] | None:
    proc = subprocess.run(
        _tt_cmd("show", run_ref, "--json"),
        env=env,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
    )
    if proc.returncode != 0:
        return None
    try:
        parsed = json.loads(proc.stdout)
    except json.JSONDecodeError:
        return None
    return parsed if isinstance(parsed, dict) else None


def _drain_pipe(proc: subprocess.Popen[str], tail: deque[str]) -> threading.Thread:
    def _worker() -> None:
        if proc.stdout is None:
            return
        for line in proc.stdout:
            tail.append(line.rstrip("\r\n"))

    thread = threading.Thread(target=_worker, daemon=True)
    thread.start()
    return thread


def _step_stop_epoch(
    cfg: CheckConfig,
    nuclei_dir: Path,
    results_dir: Path,
    env: dict[str, str],
    created_runs: list[str],
) -> tuple[str, bool]:
    help_proc = subprocess.run(
        _tt_cmd("stop", "--help"),
        env=env,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
    )
    help_text = (help_proc.stdout or "") + "\n" + (help_proc.stderr or "")
    if "--at" not in help_text:
        _log("tt stop --help omits --at; skipping epoch stop check cleanly")
        return "skipped (`tt stop --help` omits `--at`)", True

    run_name = "stop-check"
    cmd = _tt_cmd(
        "run",
        "--backend",
        cfg.backend,
        "--name",
        run_name,
        "--",
        _python_exe(),
        "train.py",
        "seed=0",
        f"epochs={STOP_CHECK_EPOCHS}",
        "limit=96",
        "base=8",
    )
    _log(f"$ {' '.join(cmd)} (background)")
    proc = subprocess.Popen(
        cmd,
        cwd=str(nuclei_dir),
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        encoding="utf-8",
        errors="replace",
        bufsize=1,
        start_new_session=hasattr(os, "killpg"),
    )
    tail_buf: deque[str] = deque(maxlen=TAIL_LINE_LIMIT)
    reader = _drain_pipe(proc, tail_buf)

    ckpt_found = False
    timed_out_exit = False
    last_beat = time.monotonic()

    try:
        wait_start = time.monotonic()
        while time.monotonic() - wait_start < STOP_CKPT_WAIT_S:
            info = _query_show_json(run_name, env)
            if info is not None and run_name not in created_runs:
                created_runs.append(run_name)
            if info is not None and info.get("checkpoints"):
                ckpt_found = True
                break
            if proc.poll() is not None:
                break
            if time.monotonic() - last_beat >= HEARTBEAT_INTERVAL_S:
                elapsed = int(time.monotonic() - wait_start)
                _log(f"[heartbeat {elapsed}s] waiting for first checkpoint of {run_name}")
                last_beat = time.monotonic()
            time.sleep(1.0)

        if not ckpt_found:
            rc = proc.poll()
            _terminate_proc(proc)
            reader.join(timeout=2.0)
            raise StepFailure(
                f"{run_name} produced no checkpoint before exiting/timing out",
                exit_code=rc,
                tail=list(tail_buf),
            )

        _run_checked(
            _tt_cmd("stop", run_name, "--at", "epoch"),
            env=env,
            label="tt stop stop-check --at epoch",
        )

        stop_wait_start = time.monotonic()
        while proc.poll() is None:
            if time.monotonic() - stop_wait_start >= STOP_EXIT_WAIT_S:
                timed_out_exit = True
                _log(f"{run_name} did not exit within {int(STOP_EXIT_WAIT_S)}s after stop")
                _terminate_proc(proc)
                break
            if time.monotonic() - last_beat >= HEARTBEAT_INTERVAL_S:
                elapsed = int(time.monotonic() - stop_wait_start)
                _log(f"[heartbeat {elapsed}s] waiting for {run_name} to stop at epoch")
                last_beat = time.monotonic()
            time.sleep(1.0)
    finally:
        _terminate_proc(proc)
        reader.join(timeout=2.0)

    final_info = _query_show_json(run_name, env)
    final_state = None
    ckpt_count = 0
    has_stop_epoch_event = False
    if final_info is not None:
        if run_name not in created_runs:
            created_runs.append(run_name)
        run_obj = final_info.get("run") or {}
        final_state = run_obj.get("state") or run_obj.get("status")
        ckpts = final_info.get("checkpoints") or []
        ckpt_count = len(ckpts)
        events = final_info.get("events") or []
        has_stop_epoch_event = any(
            isinstance(ev, dict)
            and ev.get("type") == "stop_requested"
            and ev.get("kind") == "epoch"
            for ev in events
        )

    record_payload = {
        "run_name": run_name,
        "process_exit_code": proc.returncode,
        "timed_out_waiting_for_exit": timed_out_exit,
        "final_state": final_state,
        "checkpoint_count": ckpt_count,
        "has_stop_requested_epoch_event": has_stop_epoch_event,
    }
    (results_dir / "stop_check.json").write_text(
        json.dumps(record_payload, indent=2) + "\n", encoding="utf-8"
    )
    _log(f"stop-check record: {json.dumps(record_payload)}")

    problems: list[str] = []
    if timed_out_exit:
        problems.append(f"process did not exit within {int(STOP_EXIT_WAIT_S)}s after --at epoch")
    if proc.returncode != 0 and not timed_out_exit:
        problems.append(f"process exited with code {proc.returncode}")
    if ckpt_count >= STOP_CHECK_EPOCHS:
        problems.append(f"ran all {STOP_CHECK_EPOCHS} epochs instead of stopping at epoch")
    if not has_stop_epoch_event:
        problems.append("missing stop_requested event with kind='epoch'")
    if ckpt_count < 1:
        problems.append("expected at least 1 checkpoint")
    if final_state != "stopped":
        problems.append(f"expected final state 'stopped', got {final_state!r}")

    if problems:
        raise StepFailure(
            "; ".join(problems),
            exit_code=proc.returncode,
            tail=list(tail_buf),
        )
    return f"stopped with {ckpt_count} checkpoint(s)", False


def _step_read_results(
    runs: list[str],
    nuclei_dir: Path,
    results_dir: Path,
    env: dict[str, str],
) -> tuple[str, bool]:
    if not runs:
        raise StepFailure("no runs available to summarize, compare, or report")

    errors: list[str] = []
    first_rc: int | None = None
    first_tail: list[str] = []

    actions: list[tuple[str, list[str], Path | None, Path]] = [
        (
            "summarize.py",
            [_python_exe(), "summarize.py", *runs],
            nuclei_dir,
            results_dir / "summarize.txt",
        ),
        (
            "tt compare",
            _tt_cmd("compare", *runs),
            None,
            results_dir / "compare.txt",
        ),
        (
            "tt report",
            _tt_cmd("report", *runs, "-o", str(results_dir / "report.html")),
            None,
            results_dir / "report.txt",
        ),
    ]
    for label, cmd, cwd, out_file in actions:
        rc, lines = _stream_command(cmd, env=env, cwd=cwd, label=label)
        out_file.write_text("\n".join(lines) + "\n", encoding="utf-8")
        if rc != 0:
            errors.append(f"{label} (exit {rc})")
            if first_rc is None:
                first_rc = rc
                first_tail = lines[-TAIL_LINE_LIMIT:]

    if errors:
        raise StepFailure(
            "read-results subcommand(s) failed: " + ", ".join(errors),
            exit_code=first_rc,
            tail=first_tail,
        )
    return f"saved summarize/compare/report for {len(runs)} runs", False


def _step_export_bundles(
    runs: list[str],
    results_dir: Path,
    env: dict[str, str],
) -> tuple[str, bool]:
    if not runs:
        raise StepFailure("no created runs found to export")

    bundles_dir = results_dir / "bundles"
    bundles_dir.mkdir(parents=True, exist_ok=True)
    errors: list[str] = []
    first_rc: int | None = None
    first_tail: list[str] = []

    for run_ref in runs:
        rc, lines = _stream_command(
            _tt_cmd("export", run_ref, "-o", str(bundles_dir)),
            env=env,
            label=f"tt export {run_ref}",
        )
        if rc != 0:
            errors.append(f"{run_ref} (exit {rc})")
            if first_rc is None:
                first_rc = rc
                first_tail = lines[-TAIL_LINE_LIMIT:]

    if errors:
        raise StepFailure(
            "bundle export failed for: " + ", ".join(errors),
            exit_code=first_rc,
            tail=first_tail,
        )
    return f"exported {len(runs)} bundle(s)", False


def _step_pack(
    cfg: CheckConfig,
    results_dir: Path,
    steps: list[StepRecord],
    started_at: str,
    started_monotonic: float,
) -> None:
    overall_passed = all(rec.passed for rec in steps)
    summary_payload = {
        "passed": overall_passed,
        "started_at": started_at,
        "finished_at": datetime.now(UTC).isoformat(),
        "duration_s": round(time.monotonic() - started_monotonic, 3),
        "config_source": cfg.config_source,
        "settings": {
            "backend": cfg.backend,
            "quick": cfg.quick,
            "seeds": cfg.seeds,
            "epochs": cfg.epochs,
            "base": cfg.base,
        },
        "steps": [rec.to_dict() for rec in steps],
    }
    (results_dir / "summary.json").write_text(
        json.dumps(summary_payload, indent=2) + "\n", encoding="utf-8"
    )

    cfg.out.parent.mkdir(parents=True, exist_ok=True)
    tmp_zip = cfg.out.with_name(cfg.out.name + ".tmp")
    with zipfile.ZipFile(tmp_zip, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for path in sorted(results_dir.rglob("*")):
            if path.is_file():
                zf.write(path, arcname=path.relative_to(results_dir).as_posix())
    os.replace(tmp_zip, cfg.out)


def _run_step(steps: list[StepRecord], name: str, fn: Any) -> None:
    _log(f"=== Step: {name} ===")
    t0 = time.monotonic()
    try:
        detail, skipped = fn()
        duration = time.monotonic() - t0
        steps.append(
            StepRecord(name=name, passed=True, skipped=skipped, duration_s=duration, detail=detail)
        )
        _log(f"PASS {name} ({duration:.1f}s): {detail}")
    except StepFailure as exc:
        duration = time.monotonic() - t0
        steps.append(
            StepRecord(
                name=name,
                passed=False,
                duration_s=duration,
                exit_code=exc.exit_code,
                failure=str(exc),
                tail=exc.tail[-TAIL_LINE_LIMIT:],
            )
        )
        _log(f"FAIL {name} ({duration:.1f}s): {exc}")
    except Exception as exc:
        duration = time.monotonic() - t0
        steps.append(
            StepRecord(
                name=name,
                passed=False,
                duration_s=duration,
                failure=f"{type(exc).__name__}: {exc}",
            )
        )
        _log(f"FAIL {name} ({duration:.1f}s): {type(exc).__name__}: {exc}")


def main() -> int:
    """Execute all remote verification steps and return 0 iff all pass."""
    try:
        cli_cfg, wants_help = _parse_cli_args(sys.argv[1:])
        if wants_help:
            print("Usage: python job.py [--config CONFIG_JSON]")
            return 0
        cfg = _load_config(cli_cfg)
    except Exception as exc:
        print(f"Configuration error: {exc}", file=sys.stderr, flush=True)
        return 2

    started_at = datetime.now(UTC).isoformat()
    started_monotonic = time.monotonic()

    work = cfg.work
    results_dir = work / "results"
    tt_home = work / "tt_home"
    tt_config = work / "tt_config"
    for directory in (work, results_dir, tt_home, tt_config):
        directory.mkdir(parents=True, exist_ok=True)

    env = os.environ.copy()
    env["TT_HOME"] = str(tt_home)
    env["TT_CONFIG_DIR"] = str(tt_config)
    env["TT_PROJECT_DIR"] = ""
    env["PYTHONUNBUFFERED"] = "1"
    env["TT_STRICT_DEVICE"] = "1"
    os.environ["TT_HOME"] = str(tt_home)
    os.environ["TT_CONFIG_DIR"] = str(tt_config)
    os.environ["TT_PROJECT_DIR"] = ""

    _log(f"Config loaded from {cfg.config_source}")
    _log(
        f"Settings: work={work}, out={cfg.out}, backend={cfg.backend}, "
        f"quick={cfg.quick}, seeds={cfg.seeds}, epochs={cfg.epochs}, base={cfg.base}"
    )

    steps: list[StepRecord] = []
    benchmark_runs: list[str] = []
    created_runs: list[str] = []
    nuclei_dir: Path | None = None

    _run_step(steps, "1_machine_info", lambda: _step_machine_info(results_dir, env))
    _run_step(steps, "2_install_and_version", lambda: _step_install_wheel(cfg, env))
    _run_step(steps, "3_probes_and_nvml", lambda: _step_probes(results_dir, env))
    _run_step(steps, "4_smoke_test", lambda: _step_smoke(cfg, results_dir, env))

    def _mps_unavailable() -> bool:
        return cfg.backend == "mps" and not next(
            rec.passed for rec in steps if rec.name == "4_smoke_test"
        )

    def _prepare_and_locate() -> tuple[str, bool]:
        nonlocal nuclei_dir
        if _mps_unavailable():
            return "skipped: MPS smoke test failed; see smoke step failure", True
        nuclei_dir = _locate_nuclei_dir(cfg)
        return _step_prepare_data(cfg, nuclei_dir, env)

    _run_step(steps, "5_benchmark_data", _prepare_and_locate)

    def _run_benchmarks() -> tuple[str, bool]:
        nonlocal nuclei_dir
        if _mps_unavailable():
            return "skipped: MPS smoke test failed; see smoke step failure", True
        if nuclei_dir is None:
            nuclei_dir = _locate_nuclei_dir(cfg)
        return _step_benchmark_runs(cfg, nuclei_dir, env, created_runs, benchmark_runs)

    _run_step(steps, "6_benchmark_runs", _run_benchmarks)

    def _run_stop_check() -> tuple[str, bool]:
        nonlocal nuclei_dir
        if _mps_unavailable():
            return "skipped: MPS smoke test failed; see smoke step failure", True
        if nuclei_dir is None:
            nuclei_dir = _locate_nuclei_dir(cfg)
        return _step_stop_epoch(cfg, nuclei_dir, results_dir, env, created_runs)

    _run_step(steps, "7_epoch_stop", _run_stop_check)

    def _collect_existing_runs(candidates: list[str]) -> list[str]:
        found: list[str] = []
        for candidate in dict.fromkeys(candidates):
            if _query_show_json(candidate, env) is not None:
                found.append(candidate)
        return found

    def _read_back() -> tuple[str, bool]:
        nonlocal nuclei_dir
        if _mps_unavailable():
            return "skipped: MPS smoke test failed; see smoke step failure", True
        if nuclei_dir is None:
            nuclei_dir = _locate_nuclei_dir(cfg)
        expected = [f"{cfg.backend}-seed{s}" for s in cfg.seeds]
        targets = benchmark_runs or _collect_existing_runs(expected)
        if len(targets) < 2:
            targets = _collect_existing_runs([*targets, "stop-check"])
        return _step_read_results(targets, nuclei_dir, results_dir, env)

    _run_step(steps, "8_read_results", _read_back)

    def _export_all() -> tuple[str, bool]:
        expected = [f"{cfg.backend}-seed{s}" for s in cfg.seeds] + ["stop-check"]
        targets = _collect_existing_runs([*created_runs, *expected])
        return _step_export_bundles(targets, results_dir, env)

    _run_step(steps, "9_export_bundles", _export_all)

    pack_error: str | None = None
    _log("=== Step: 10_pack_results ===")
    t_pack = time.monotonic()
    try:
        pack_rec = StepRecord(name="10_pack_results", passed=True)
        steps.append(pack_rec)
        _step_pack(cfg, results_dir, steps, started_at, started_monotonic)
        pack_rec.duration_s = round(time.monotonic() - t_pack, 3)
        _log(f"PASS 10_pack_results ({pack_rec.duration_s:.1f}s)")
    except Exception as exc:
        pack_error = f"{type(exc).__name__}: {exc}"
        steps[-1] = StepRecord(
            name="10_pack_results",
            passed=False,
            duration_s=time.monotonic() - t_pack,
            failure=pack_error,
        )
        _log(f"FAIL 10_pack_results: {pack_error}")

    passed_count = sum(1 for rec in steps if rec.passed)
    total_count = len(steps)
    all_passed = passed_count == total_count and pack_error is None
    verdict = "PASS" if all_passed else "FAIL"
    print(f"Results archive: {cfg.out}", flush=True)
    print(f"VERDICT: {verdict} ({passed_count}/{total_count} steps passed)", flush=True)
    return 0 if all_passed else 1


if __name__ == "__main__":
    code = main()
    if code != 0 or not _in_ipython():
        raise SystemExit(code)
