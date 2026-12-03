"""Build an analysis spec on the CPU without a run or checkpoint."""

from __future__ import annotations

import argparse
import contextlib
import json
import os
import re
import sys
import traceback
from types import SimpleNamespace

import torch

from ..launcher.read_cli import json_document
from ..probes.preflight import HARDWARE_ENV, read_hardware
from ..sdk.config import Config, _set_dotted, parse_value
from ..torch.preflight import estimate, format_report, include_checkpoints, include_data
from . import Context
from .runner import _load_spec


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--spec", required=True)
    parser.add_argument("--eval-batch-size", type=int)
    parser.add_argument("--batch-size", required=True, type=int)
    parser.add_argument("--precision", default="fp32", choices=["fp32", "amp"])
    parser.add_argument("--optimizer", default="adamw")
    parser.add_argument("--backend")
    parser.add_argument("--option", action="append", default=[])
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args(argv)
    config = json.loads(os.environ.get("TT_PREFLIGHT_CONFIG", "{}"))
    for option in args.option:
        key, sep, value = option.partition("=")
        if not sep:
            parser.error("overrides must be key=value")
        _set_dotted(config, key, parse_value(value))
    request = SimpleNamespace(
        run=None,
        config=Config(config),
        device=torch.device("cpu"),
        backend="cpu",
        state=None,
        checkpoint=None,
        step=None,
    )
    hardware = read_hardware(os.environ.get(HARDWARE_ENV))
    output = sys.stdout
    # Project prints must not corrupt the command's one JSON document.
    with contextlib.redirect_stdout(sys.stderr):
        try:
            context = _load_spec(args.spec)(request)
        except (AttributeError, KeyError) as exc:
            config_access = {Config.__getattr__.__code__, Config.__getitem__.__code__}
            if not any(
                frame.f_code in config_access for frame, _ in traceback.walk_tb(exc.__traceback__)
            ):
                raise
            match = re.fullmatch(r"config has no key '([^']+)'", str(exc))
            if isinstance(exc, AttributeError) and not match:
                raise
            key = match[1] if match else str(exc.args[0])
            message = (
                f"Missing setting {key!r}: there is no run to take it from; "
                f"pass {key}=32 after the options, or --like RUN."
            )
            if args.json:
                with contextlib.redirect_stdout(output):
                    print(json_document({"error": {"kind": "usage", "message": message}}))
            print("tt preflight: " + message, file=sys.stderr)
            return 2
        if not isinstance(context, Context):
            parser.error("the spec must return an analysis Context")
        if context.loader is not None:
            batch = next(iter(context.loader))
        elif context.inputs is not None:
            batch = context.inputs
        else:
            parser.error("the spec needs a loader or inputs")
        report = estimate(
            context.model,
            batch,
            batch_size=args.batch_size,
            eval_batch_size=args.eval_batch_size,
            optimizer=args.optimizer,
            hardware=hardware,
            precision=args.precision,
            target="cpu" if args.backend == "cpu" else "gpu",
            loss_fn=context.loss_fn if context.loader is not None else None,
            forward=context.forward if context.loader is None else None,
        )
        # The launcher's reading was taken before this process loaded the data; without
        # one, `estimate` read free memory here, after the spec had loaded it.
        include_data(
            report,
            context.loader if context.loader is not None else context.inputs,
            batch,
            held=hardware is None,
        )
        policy = config.get("checkpoints", {})
        include_checkpoints(
            report,
            SimpleNamespace(
                keep_last=policy.get("keep_last", 3),
                best_metric=policy.get("best_metric"),
                keep_every=policy.get("keep_every", 0),
                keep_improved=policy.get("keep_improved", False),
            ),
        )
        report["target_backend"] = args.backend
    print(json_document(report) if args.json else format_report(report))
    return 9 if any(r["status"] == "does not fit" for r in report["resources"].values()) else 0


if __name__ == "__main__":
    sys.exit(main())
