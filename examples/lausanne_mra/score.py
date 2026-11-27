"""Score saved weights of the Lausanne example again on whole scans. It trains nothing.

    tt run --backend cuda -- python score.py weights=FILE.pt data=DATA/prepared aggregate=centre

It runs train.py's final detection, with train.py's own functions, on the weights of a run
that has ended: over the whole validation scans where prepare.py kept them (`--val-scans` or
`--scans-only`), then over the test scans. A choice about the detection, such as `aggregate`,
belongs to the validation scans; the test scans only report what the choice gave.

With the settings of the run that saved the weights (`amp=true` if it trained with mixed
precision, and the `aggregate` its result names: `mean` for a run from before the setting
existed), on the same device, it gives the figures that run logged at its end.

    python score.py --probe FILE.pt

only looks at a checkpoint: it loads it as a scoring would, prints its epoch, step, width,
depth and validation figures on one line, and starts no run. job.py does this before it
fetches any data, so that a wrong file is found before the download and not after it.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import torch
from train import DEFAULTS as TRAIN_DEFAULTS
from train import (
    UNet3d,
    _finite,
    _sha256,
    check_aggregate,
    configure_amp,
    detect_scans,
    detection_metrics,
    read_meta,
)

import training_tracker as tt
from training_tracker.torch import load_checkpoint, select_device

DEFAULTS = {
    # The checkpoint to score, a file train.py saved.
    "weights": "",
    # The folder prepare.py wrote: meta.json, test/ and, for the validation scans, val/.
    "data": TRAIN_DEFAULTS["data"],
    # The id of the run that saved the weights, when it is known. Recorded, never looked up.
    "source_run": "",
    # The detection's own settings start from train.py's, so that the two cannot drift apart.
    **{
        name: TRAIN_DEFAULTS[name]
        for name in (
            "aggregate",
            "amp",
            "eval_batch_size",
            "threshold",
            "min_voxels",
            "connectivity",
            "overlap",
            "skip_below",
            "threads",
        )
    },
}
# What is declared for each split that is scored, with the direction that is better.
DECLARED = (
    ("lesion_sensitivity", "max"),
    ("subject_sensitivity", "max"),
    ("fp_per_subject", "min"),
    ("subject_auc", "max"),
)


def model_shape(weights: dict[str, Any]) -> tuple[int, int]:
    """The width and depth (`base`, `levels`) of the U-Net these weights belong to.

    Read from the weights themselves, so that no setting can disagree with the checkpoint.
    """
    first = weights.get("down.0.block.0.weight")
    if first is None or first.ndim != 5:
        raise ValueError("the weights are not those of this example's U-Net")
    levels = len({name.split(".")[1] for name in weights if name.startswith("down.")})
    return int(first.shape[0]), levels


def load_model(path: Path) -> tuple[dict[str, Any], UNet3d, int, int]:
    """The checkpoint at `path`, its weights in a model of their own width and depth.

    Shared by the scoring and by `--probe`, so that a file the one accepts the other loads.
    """
    state = load_checkpoint(path)
    weights = state.get("model") if isinstance(state, dict) else None
    if not isinstance(weights, dict):
        raise ValueError(f"{path.name} holds no model: it is not a checkpoint train.py saved")
    base, levels = model_shape(weights)
    model = UNet3d(base=base, levels=levels)
    model.load_state_dict(weights)
    return state, model, base, levels


def probe(path: Path) -> str:
    """One line that says which checkpoint a file is, or an error if score.py could not use it."""
    state, _, base, levels = load_model(path)
    val = state.get("val") or {}
    # train.py keeps its speed in the same record; it is not a validation figure.
    names = sorted(name for name in val if name.startswith("val/"))
    figures = ", ".join(f"{name} {val[name]:.4g}" for name in names)
    return (
        f"epoch {int(state.get('epoch', 0))}, step {int(state.get('step', 0))}, "
        f"{base} channels, {levels} poolings, {figures or 'no validation figures'}"
    )


def check_sides(meta: dict[str, Any], splits: list[str]) -> None:
    """Raise if a subject whose scans are scored is also on another side of the split."""
    sides = {split: {entry["subject"] for entry in meta[f"{split}_files"]} for split in splits}
    sides["train"] = set((meta.get("subjects") or {}).get("train") or [])
    names = sorted(sides)
    for index, a in enumerate(names):
        for b in names[index + 1 :]:
            shared = sides[a] & sides[b]
            if shared:
                raise ValueError(f"subjects on both the {a} and {b} sides: {sorted(shared)[:5]}")


def main() -> None:
    if "--probe" in sys.argv[1:]:
        # Before any run exists: a look at a file is not a result to keep.
        if len(sys.argv) != 3 or sys.argv[1] != "--probe":
            raise SystemExit("score.py --probe takes one file, the checkpoint to look at")
        print(probe(Path(sys.argv[2]).expanduser()))
        return
    run = tt.init(project="lausanne-mra", config=DEFAULTS)
    cfg = run.config
    aggregate = check_aggregate(str(cfg.aggregate))
    if int(cfg.threads) > 0:
        torch.set_num_threads(int(cfg.threads))
    weights_path = Path(str(cfg.weights)).expanduser()
    if not str(cfg.weights) or not weights_path.is_file():
        raise FileNotFoundError(f"weights={cfg.weights!s} is not a file: name a saved checkpoint")
    backend = select_device(run)
    device = backend.device
    print(f"backend: {backend.name} on {backend.device_name} ({backend.framework})")

    directory = Path(str(cfg.data)).expanduser()
    meta = read_meta(directory)
    splits = [split for split in ("val", "test") if meta.get(f"{split}_files")]
    if "test" not in splits:
        raise ValueError(f"{directory / 'meta.json'} lists no test scans")
    check_sides(meta, splits)

    state, model, base, levels = load_model(weights_path)
    size = int(meta["settings"]["patch"])
    if size % 2**levels:
        raise ValueError(f"a patch of {size} voxels cannot be halved {levels} times")
    model = model.to(device)
    chosen_epoch = int(state.get("epoch", 0))
    source_run = str(cfg.source_run)
    digest = _sha256(weights_path)
    run.event(
        "weights",
        sha256=digest,
        source_run=source_run,
        epoch=chosen_epoch,
        step=int(state.get("step", 0)),
        val=state.get("val", {}),
        base=base,
        levels=levels,
    )
    run.log_artifact(Path(__file__), kind="source")
    run.log_artifact(Path(__file__).with_name("train.py"), kind="source")
    run.log_artifact(directory / "meta.json", kind="data", name="prepared-meta.json")
    autocast_ctx, _, _ = configure_amp(run, backend, bool(cfg.amp))

    run.declare_task("detection")
    for split in splits:
        for name, direction in DECLARED:
            # The validation scans lead where there are any: they are what a choice is made on.
            primary = (split, name) == ("val", "lesion_sensitivity")
            run.declare_metric(f"{split}/{name}", direction, split=split, primary=primary)

    print(
        f"scoring the weights of epoch {chosen_epoch} ({base} channels, {levels} poolings), "
        f"aggregate={aggregate}, on {' and '.join(splits)} scans"
    )
    figures: dict[str, dict[str, float]] = {}
    for split in splits:
        subjects = detect_scans(model, directory, meta, device, autocast_ctx, cfg, split)
        results = detection_metrics(subjects, float(cfg.threshold), prefix=split)
        # This run has no steps of its own; the step the weights were saved at is in the event.
        run.log(results, step=0)
        results_file = run.dir / f"{split}_subjects.json"
        results_file.write_text(
            json.dumps(
                {"chosen_epoch": chosen_epoch, "aggregate": aggregate, "subjects": subjects},
                indent=1,
            )
            + "\n",
            encoding="utf-8",
        )
        run.log_artifact(results_file, kind="predictions")
        results_file.unlink(missing_ok=True)
        figures[split] = {
            key.removeprefix(f"{split}/"): value for key, value in _finite(results).items()
        }
        print(
            f"{split}: {results[f'{split}/lesion_sensitivity']:.3f} of lesions found, "
            f"{results[f'{split}/fp_per_subject']:.2f} false positives per subject, "
            f"subject AUC {results[f'{split}/subject_auc']:.3f}"
        )
    run.event(
        "result",
        aggregate=aggregate,
        source_run=source_run,
        weights_sha256=digest,
        epoch=chosen_epoch,
        val=state.get("val", {}),
        # The test figures by their bare names, as train.py's own result has them.
        **figures["test"],
        **({"val_scans": figures["val"]} if "val" in figures else {}),
    )
    run.finish()


if __name__ == "__main__":
    main()
