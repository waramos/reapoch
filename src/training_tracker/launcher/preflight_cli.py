"""Launch a CPU pre-flight check in the project's training environment."""

from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
from pathlib import Path

from ..probes.preflight import HARDWARE_ENV, scan_hardware
from . import envspec
from .read_cli import ReadError


def cmd_preflight(args):
    from .cli import _resolve, _validate_backend_names
    from .supervisor import _sdk_path

    if args.batch_size < 1:
        raise ReadError("tt preflight: --batch-size must be a positive integer")
    for option in args.options:
        if not re.fullmatch(r"[A-Za-z_][\w-]*(?:\.[A-Za-z_][\w-]*)*=.*", option, re.DOTALL):
            raise ReadError("tt preflight: overrides must be key=value with dotted identifiers")
    config = _resolve(args.like).config() if args.like else {}
    if args.backend:
        try:
            _validate_backend_names([args.backend], "tt preflight")
        except SystemExit as exc:
            raise ReadError(str(exc)) from None
    given = args.spec
    head, colon, tail = given.rpartition(":")
    function = tail if colon and tail.isidentifier() and len(head) > 1 else None
    path = Path(head if function else given).resolve()
    if not path.is_file():
        raise ReadError(f"tt preflight: no spec file at {path}")
    spec = (
        envspec.from_flag(args.env)
        if args.env
        else (envspec.for_backend(args.backend) if args.backend else None)
    )
    spec = spec or envspec.EnvSpec("current")
    command = [
        envspec.default_python(),
        "-m",
        "training_tracker.analysis.preflight_runner",
        "--spec",
        str(path) + (f":{function}" if function else ""),
        "--batch-size",
        str(args.batch_size),
        "--precision",
        args.precision,
        "--optimizer",
        args.optimizer,
    ]
    if args.eval_batch_size is not None:
        command += ["--eval-batch-size", str(args.eval_batch_size)]
    if args.backend:
        command += ["--backend", args.backend]
    if args.json:
        command += ["--json"]
    for option in args.options:
        command += ["--option", option]
    hardware = scan_hardware(gpu=args.backend != "cpu")
    env = dict(os.environ)
    env.update(TT_BACKEND="cpu", PYTHONUNBUFFERED="1")
    # Specs receive CPU explicitly; hide the cards from an accidental selection as well.
    # Not for ROCm: a ROCm build can abort at startup under a value that hides every card,
    # so there the CPU request and the estimator's refusal of device tensors are the guard.
    if args.backend != "rocm":
        env["CUDA_VISIBLE_DEVICES"] = ""
    argv, env = envspec.build(spec, command, env)
    # Imported here: `envs` reads the launcher.
    from ..envs.tools import resolve_command

    try:
        argv[0] = resolve_command(argv[0], env.get("PATH") or env.get("Path"))
    except FileNotFoundError:
        raise SystemExit(f"tt preflight: could not start {argv[0]}: not found on PATH") from None
    env[HARDWARE_ENV] = json.dumps(hardware)
    env["TT_PREFLIGHT_CONFIG"] = json.dumps(config)
    env["PYTHONPATH"] = os.pathsep.join(p for p in (_sdk_path(), env.get("PYTHONPATH", "")) if p)
    return subprocess.run(argv, env=env, cwd=path.parent).returncode


def _positive(value):
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError("must be a positive integer")
    return number


def register(sub):
    parser = sub.add_parser(
        "preflight",
        help="estimate training memory on the CPU before launch",
        description=(
            "Estimate, on the CPU, whether a training fits the GPU, host memory and disk, "
            "and say what would fit when it does not. Nothing is started on the GPU. "
            "Exit code 9 means a resource does not fit."
        ),
        epilog="example: tt preflight --spec analysis_spec.py --batch-size 32 --like RUN",
    )
    parser.add_argument(
        "--spec",
        default="analysis_spec.py",
        help="the analysis spec that builds the model and a batch (default: analysis_spec.py)",
    )
    parser.add_argument(
        "--batch-size", type=_positive, required=True, metavar="N", help="the training batch size"
    )
    parser.add_argument(
        "--eval-batch-size",
        type=_positive,
        metavar="N",
        help="the evaluation batch size, when evaluation should be estimated as well",
    )
    parser.add_argument(
        "--precision",
        choices=["fp32", "amp"],
        default="fp32",
        help="float32, or mixed precision (default: fp32)",
    )
    parser.add_argument(
        "--optimizer",
        type=str.lower,
        choices=["sgd", "sgd_momentum", "adam", "adamw", "rmsprop"],
        default="adamw",
        help="the optimiser, for the state it keeps (default: adamw)",
    )
    parser.add_argument(
        "--like", metavar="RUN", help="take the settings from this run's recorded configuration"
    )
    parser.add_argument(
        "--backend", help="the backend the training will use; cpu leaves the GPU out of the verdict"
    )
    parser.add_argument("-e", "--env", help="the environment to run the check in, as for tt run")
    parser.add_argument("--json", action="store_true", help="print strict JSON")
    parser.add_argument(
        "options", nargs="*", metavar="key=value", help="settings the spec reads, such as base=32"
    )
    parser.set_defaults(func=cmd_preflight)
