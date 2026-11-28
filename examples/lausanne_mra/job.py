"""The remote side of colab.sh: prepare the data and train under `tt run`, on the Colab machine.

Standard library only. colab.sh sends it with `colab exec -f`, and it reads its settings from
/content/lausanne/config.json (or `--config FILE`). Steps that fail are recorded and the rest
still run, so the results archive always says what happened:

    install the wheel -> unpack this example -> prepare.py --val-scans
    -> tt run train.py per seed -> tt export each run -> results.zip

With a `score` object in the settings nothing is trained. Saved weights, uploaded beside the
wheel, are scored again on whole scans, once for each way of combining the windows:

    install the wheel -> unpack this example -> look at the weights -> prepare.py --scans-only
    -> tt run score.py per aggregate -> tt export each run -> results.zip

The look at the weights comes before the data: the file is there, it is the file that was
sent, and score.py can load it. A wrong one stops the job before the download it would waste.

The store is /content/lausanne/work/tt_home, the path colab.sh gives `tt pull --follow`.
"""

from __future__ import annotations

import builtins
import hashlib
import json
import os
import queue
import re
import subprocess
import sys
import threading
import time
import zipfile
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

DEFAULT_CONFIG = "/content/lausanne/config.json"
EXAMPLE = "examples/lausanne_mra"
HEARTBEAT_S = 15.0
TAIL_LINES = 40
# train.py's AGGREGATES, repeated: this file keeps to the standard library and train.py
# imports torch. A test holds the two together.
AGGREGATES = ("mean", "centre")


@dataclass
class Settings:
    """What colab.sh asked for, with the defaults of a full or a quick pass filled in."""

    root: Path
    wheel: str | None
    example_zip: str | None
    backend: str
    quick: bool
    seeds: list[int]
    epochs: int
    limit: int
    base: int
    prepare_options: list[str] = field(default_factory=list)
    train_overrides: dict[str, Any] = field(default_factory=dict)
    # Set to score saved weights instead of training: weights, source_run, sha256 and
    # aggregates.
    score: dict[str, Any] | None = None

    @property
    def work(self) -> Path:
        return self.root / "work"

    @property
    def tt_home(self) -> Path:
        return self.work / "tt_home"

    @property
    def raw(self) -> Path:
        # Outside the work folder, so neither the results archive nor a pull carries it.
        return self.root / "raw"

    @property
    def prepared(self) -> Path:
        return self.root / "prepared"

    @property
    def out(self) -> Path:
        return self.root / "results.zip"


def load_score(raw: Any) -> dict[str, Any] | None:
    """The `score` object of the settings, checked here so that no step runs on a bad one."""
    if raw is None:
        return None
    if not isinstance(raw, dict):
        raise ValueError("score must be an object with the weights to score")
    weights = raw.get("weights")
    if not isinstance(weights, str) or not weights.strip():
        raise ValueError("score.weights must be the path of the saved weights on this machine")
    aggregates = raw.get("aggregates")
    if aggregates is None:
        aggregates = list(AGGREGATES)
    allowed = ", ".join(AGGREGATES)
    if not isinstance(aggregates, list) or not aggregates:
        raise ValueError(f"score.aggregates must be a list of one or more of: {allowed}")
    for aggregate in aggregates:
        if aggregate not in AGGREGATES:
            raise ValueError(f"score.aggregates: {aggregate!r} is not one of: {allowed}")
    if len(set(aggregates)) != len(aggregates):
        # Each aggregate is one run, named after it.
        raise ValueError(f"score.aggregates names one twice: {aggregates}")
    # What the file hashed to where it was sent from. Optional: not every sender has it.
    digest = raw.get("sha256") or ""
    if not isinstance(digest, str) or (digest and not re.fullmatch("[0-9a-f]{64}", digest)):
        raise ValueError("score.sha256 must be the weights' SHA-256, as 64 lower-case hex digits")
    return {
        "weights": weights,
        "source_run": str(raw.get("source_run") or ""),
        "sha256": digest,
        "aggregates": list(aggregates),
    }


def load_settings(raw: dict[str, Any]) -> Settings:
    quick = bool(raw.get("quick", False))
    seeds = [int(s) for s in raw.get("seeds") or [0]]
    if not seeds:
        raise ValueError("seeds cannot be empty")
    return Settings(
        root=Path(str(raw.get("root") or "/content/lausanne")),
        wheel=raw.get("wheel") or None,
        example_zip=raw.get("example_zip") or None,
        backend=str(raw.get("backend") or "cuda"),
        quick=quick,
        seeds=seeds,
        epochs=int(raw.get("epochs") or (2 if quick else 40)),
        limit=int(raw.get("limit") or (6 if quick else 0)),
        base=int(raw.get("base") or (8 if quick else 16)),
        prepare_options=[str(o) for o in raw.get("prepare_options") or []],
        train_overrides=dict(raw.get("train_overrides") or {}),
        score=load_score(raw.get("score")),
    )


def prepare_arguments(settings: Settings) -> list[str]:
    """The command line of prepare.py, after the interpreter."""
    args = ["prepare.py", str(settings.raw), str(settings.prepared), "--download"]
    if settings.limit > 0:
        args += ["--limit", str(settings.limit)]
    if settings.score:
        # Scoring reads whole scans alone; the patches are two thirds of the preparation.
        args.append("--scans-only")
    else:
        # A training run ends by scoring the whole validation scans too, so they are kept.
        args.append("--val-scans")
    return args + settings.prepare_options


def train_arguments(settings: Settings, seed: int) -> list[str]:
    """The command line of train.py, after the interpreter, as `tt run` is given it."""
    overrides: dict[str, Any] = {
        "data": str(settings.prepared),
        "seed": seed,
        "epochs": settings.epochs,
        "base": settings.base,
    }
    # train.py leaves mixed precision off unless asked; on a CUDA GPU it is worth asking.
    if settings.backend == "cuda":
        overrides["amp"] = "true"
    overrides.update(settings.train_overrides)
    return ["train.py", *(f"{key}={value}" for key, value in overrides.items())]


def score_arguments(settings: Settings, aggregate: str) -> list[str]:
    """The command line of score.py, after the interpreter, as `tt run` is given it."""
    if not settings.score:
        raise ValueError("the settings have no score object")
    overrides: dict[str, Any] = {
        "weights": settings.score["weights"],
        "data": str(settings.prepared),
        "aggregate": aggregate,
    }
    if settings.score["source_run"]:
        overrides["source_run"] = settings.score["source_run"]
    # As for training: the figures are to be compared with a run that trained with it.
    if settings.backend == "cuda":
        overrides["amp"] = "true"
    return ["score.py", *(f"{key}={value}" for key, value in overrides.items())]


def probe_arguments(settings: Settings) -> list[str]:
    """The command line that has score.py look at the weights, after the interpreter."""
    if not settings.score:
        raise ValueError("the settings have no score object")
    return ["score.py", "--probe", settings.score["weights"]]


def export_arguments(run: str, bundles: Path) -> list[str]:
    """The command line of `tt export` for one run, after `tt`."""
    # With the checkpoints: without a pull, the bundle is all that outlives this machine.
    return ["export", run, "-o", str(bundles), "--checkpoints"]


def run_name(seed: int) -> str:
    return f"lausanne-seed{seed}"


def score_name(aggregate: str, quick: bool = False) -> str:
    # A quick pass and a full one end in the same store at home, where two runs of one name
    # cannot be told apart by it.
    return f"lausanne-score-{'quick-' if quick else ''}{aggregate}"


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while block := handle.read(1 << 22):
            digest.update(block)
    return digest.hexdigest()


def _log(message: str) -> None:
    print(f"[{datetime.now(UTC).strftime('%H:%M:%S')}] {message}", flush=True)


def _stream(cmd: list[str], env: dict[str, str], cwd: Path | None = None) -> tuple[int, list[str]]:
    """Run a command, echoing its output, with a heartbeat while it is quiet."""
    _log("$ " + " ".join(cmd))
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
    lines: queue.Queue[str | None] = queue.Queue()

    def read() -> None:
        assert proc.stdout is not None
        for line in proc.stdout:
            lines.put(line.rstrip("\r\n"))
        lines.put(None)

    threading.Thread(target=read, daemon=True).start()
    seen: list[str] = []
    started = time.monotonic()
    while True:
        try:
            line = lines.get(timeout=HEARTBEAT_S)
        except queue.Empty:
            _log(f"still running after {int(time.monotonic() - started)} s")
            continue
        if line is None:
            break
        seen.append(line)
        print(line, flush=True)
    return proc.wait(), seen


class StepFailed(RuntimeError):
    def __init__(self, message: str, tail: list[str] | None = None) -> None:
        super().__init__(message)
        self.tail = tail or []


def _checked(cmd: list[str], env: dict[str, str], cwd: Path | None = None) -> list[str]:
    code, lines = _stream(cmd, env, cwd)
    if code != 0:
        raise StepFailed(f"exit {code}: {' '.join(cmd)}", lines[-TAIL_LINES:])
    return lines


def _tt(*args: str) -> list[str]:
    return [sys.executable, "-m", "training_tracker.launcher.cli", *args]


def unpack_example(
    zip_path: Path, destination: Path, scripts: tuple[str, ...] = ("train.py",)
) -> Path:
    """Extract the example archive, refusing entries that would land outside `destination`.

    `scripts` are the files the steps to come will run; one that is missing stops the job
    here, before the data is fetched for it.
    """
    destination = destination.resolve()
    destination.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(zip_path) as archive:
        for member in archive.infolist():
            path = Path(member.filename)
            target = (destination / path).resolve()
            if path.is_absolute() or ".." in path.parts or destination not in target.parents:
                raise StepFailed(f"unsafe entry in {zip_path.name}: {member.filename}")
        archive.extractall(destination)
    example = destination / EXAMPLE
    for script in scripts:
        if not (example / script).is_file():
            raise StepFailed(f"{EXAMPLE}/{script} is not in {zip_path.name}")
    return example


def main() -> int:
    config_path = Path(DEFAULT_CONFIG)
    if "--config" in sys.argv[1:]:
        config_path = Path(sys.argv[sys.argv.index("--config") + 1])
    raw = json.loads(config_path.read_text(encoding="utf-8"))
    settings = load_settings(raw)
    results = settings.work / "results"
    for directory in (results, settings.tt_home, settings.work / "tt_config"):
        directory.mkdir(parents=True, exist_ok=True)
    env = os.environ.copy()
    env.update(
        {
            "TT_HOME": str(settings.tt_home),
            "TT_CONFIG_DIR": str(settings.work / "tt_config"),
            "TT_PROJECT_DIR": "",
            "PYTHONUNBUFFERED": "1",
            # A run that cannot have the GPU it was sent for fails instead of training on
            # the processor for hours.
            "TT_STRICT_DEVICE": "1",
        }
    )
    # The pre-flight estimate is recorded but never stops a run: it has not been compared
    # with this machine yet.
    env.setdefault("TT_PREFLIGHT", "warn")
    commit, dirty = raw.get("git_commit"), raw.get("git_dirty")
    if isinstance(commit, str) and isinstance(dirty, bool):
        env["REAPOCH_LAUNCH_GIT_COMMIT"] = commit
        env["REAPOCH_LAUNCH_GIT_DIRTY"] = "true" if dirty else "false"
    else:
        env.pop("REAPOCH_LAUNCH_GIT_COMMIT", None)
        env.pop("REAPOCH_LAUNCH_GIT_DIRTY", None)
    steps: list[dict[str, Any]] = []
    state: dict[str, Any] = {"example": None, "runs": []}

    def step(name: str, action) -> bool:
        _log(f"=== {name} ===")
        started = time.monotonic()
        record: dict[str, Any] = {"name": name}
        try:
            record["detail"] = action()
            record["passed"] = True
        except Exception as exc:  # noqa: BLE001 - every failure is recorded, then the next step
            record.update(passed=False, failure=f"{type(exc).__name__}: {exc}")
            record["tail"] = getattr(exc, "tail", [])
            _log(f"FAIL {name}: {exc}")
        record["seconds"] = round(time.monotonic() - started, 1)
        steps.append(record)
        return record["passed"]

    def install() -> str:
        if settings.wheel:
            _checked([sys.executable, "-m", "pip", "install", "--no-deps", settings.wheel], env)
        probe = "import numpy, torch; print(torch.__version__, torch.cuda.is_available())"
        lines = _checked([sys.executable, "-c", probe], env)
        return _checked(_tt("--version"), env)[-1] + "; torch, cuda: " + lines[-1]

    def unpack() -> str:
        if not settings.example_zip:
            raise StepFailed("no example_zip in the settings")
        scripts = ("train.py", "score.py") if settings.score else ("train.py",)
        state["example"] = unpack_example(
            Path(settings.example_zip), settings.work / "src", scripts
        )
        return str(state["example"])

    def weights() -> str:
        path = Path(settings.score["weights"])
        if not path.is_file():
            raise StepFailed(f"the weights to score did not arrive: {path} is not there")
        sent = settings.score["sha256"]
        if sent:
            found = _sha256(path)
            if found != sent:
                raise StepFailed(
                    f"{path.name} is not the file that was sent: its SHA-256 is {found}, not {sent}"
                )
        # score.py and not this file loads it: that takes torch, and the same code will
        # load it again for the scoring.
        looked = [sys.executable, *probe_arguments(settings)]
        return _checked(looked, env, cwd=state["example"])[-1]

    def prepare() -> str:
        _checked([sys.executable, *prepare_arguments(settings)], env, cwd=state["example"])
        meta = settings.prepared / "meta.json"
        (results / "prepared-meta.json").write_bytes(meta.read_bytes())
        return json.dumps(json.loads(meta.read_text(encoding="utf-8"))["counts"])

    def train(seed: int) -> str:
        name = run_name(seed)
        cmd = _tt("run", "--backend", settings.backend, "--name", name, "--", sys.executable)
        _checked(cmd + train_arguments(settings, seed), env, cwd=state["example"])
        state["runs"].append(name)
        return name

    def score(aggregate: str) -> str:
        name = score_name(aggregate, settings.quick)
        cmd = _tt("run", "--backend", settings.backend, "--name", name, "--", sys.executable)
        _checked(cmd + score_arguments(settings, aggregate), env, cwd=state["example"])
        state["runs"].append(name)
        return name

    def export() -> str:
        bundles = results / "bundles"
        bundles.mkdir(exist_ok=True)
        for name in state["runs"]:
            _checked(_tt(*export_arguments(name, bundles)), env)
        return f"{len(state['runs'])} bundles"

    ready = step("install", install) and step("unpack", unpack)
    if ready and settings.score:
        # Before the download and the resampling, which a file that cannot be scored would
        # waste: the weights are otherwise first opened after both.
        ready = step("weights", weights)
    ready = ready and step("prepare", prepare)
    if ready and settings.score:
        for aggregate in settings.score["aggregates"]:
            step(f"score {aggregate}", lambda aggregate=aggregate: score(aggregate))
    elif ready:
        for seed in settings.seeds:
            step(f"train seed {seed}", lambda seed=seed: train(seed))
    if state["runs"]:
        step("export", export)
    passed = ready and all(s["passed"] for s in steps)
    summary = {"passed": passed, "settings": {**vars(settings), "root": str(settings.root)}}
    (results / "summary.json").write_text(
        json.dumps({**summary, "steps": steps}, indent=2, default=str) + "\n", encoding="utf-8"
    )
    partial = settings.out.with_name(settings.out.name + ".partial")
    with zipfile.ZipFile(partial, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        for path in sorted(results.rglob("*")):
            if path.is_file():
                archive.write(path, arcname=path.relative_to(results).as_posix())
    os.replace(partial, settings.out)
    _log(f"results: {settings.out}; {'PASS' if passed else 'FAIL'}")
    return 0 if passed else 1


def _in_ipython() -> bool:
    return hasattr(builtins, "__IPYTHON__") or "ipykernel" in sys.modules


if __name__ == "__main__":
    code = main()
    # `colab exec` runs this in a kernel, where SystemExit(0) would read as an error.
    if code != 0 or not _in_ipython():
        raise SystemExit(code)
