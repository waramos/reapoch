"""Summarise the vessel runs of one group: a table on standard output and one figure.

    python summarize.py STORE_DIR OUT.png [GROUP]

Reads finished runs straight from the store's files and changes nothing. A run counts when its
`result` event exists; the epoch it reports was chosen on validation AUC alone.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

# Published test AUC on VesselMNIST3D at 28 voxels (Yang et al., MedMNIST v2, 2023, table 4).
PUBLISHED = [("ResNet-18 + ACS", 0.930), ("auto-sklearn", 0.910), ("ResNet-18 + 3D", 0.874)]
ARMS = {"pretrained": ("#2a78d6", "ImageNet start"), "scratch": ("#eb6834", "random start")}
INK, SECONDARY, MUTED, GRID, AXIS, SURFACE = (
    "#0b0b0b",
    "#52514e",
    "#898781",
    "#e1e0d9",
    "#c3c2b7",
    "#fcfcfb",
)


def read_jsonl(path: Path) -> list[dict]:
    rows = []
    for line in path.read_bytes().splitlines():
        # A machine that stopped mid-write leaves zero bytes at the end of a file.
        line = line.replace(b"\x00", b"").strip()
        if line:
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError:
                pass
    return rows


def load(store: Path, group: str) -> list[dict]:
    runs = []
    for folder in sorted((store / "runs").iterdir()):
        meta_file = folder / "run.json"
        if not meta_file.exists():
            continue
        meta = json.loads(meta_file.read_text(encoding="utf-8"))
        if meta.get("group") != group:
            continue
        result = [row for row in read_jsonl(folder / "events.jsonl") if row.get("type") == "result"]
        if not result:
            continue
        epochs = [
            row["m"]
            for row in read_jsonl(folder / "metrics" / "scalars.jsonl")
            if "val/auc" in row.get("m", {})
        ]
        config = json.loads((folder / "config.json").read_text(encoding="utf-8"))
        config = config.get("config", config)
        arm = "pretrained" if "pretrained" in meta.get("tags", []) else "scratch"
        scores = np.load(folder / "artifacts" / "predictions.npz", allow_pickle=False)
        runs.append(
            {
                "id": meta["id"],
                "name": meta["name"],
                "arm": arm,
                "seed": config.get("seed"),
                "epochs": epochs,
                "result": result[-1],
                "test_scores": scores["test_scores"],
                "test_labels": scores["test_labels"],
            }
        )
    return runs


def roc(scores: np.ndarray, labels: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    order = np.argsort(-scores, kind="mergesort")
    positive = labels[order].astype(bool)
    tpr = np.concatenate([[0.0], np.cumsum(positive) / max(positive.sum(), 1)])
    fpr = np.concatenate([[0.0], np.cumsum(~positive) / max((~positive).sum(), 1)])
    return fpr, tpr


def style(axis, title: str, xlabel: str, ylabel: str) -> None:
    axis.set_facecolor(SURFACE)
    axis.set_title(title, loc="left", fontsize=11, color=INK, pad=10)
    axis.set_xlabel(xlabel, fontsize=9, color=SECONDARY)
    axis.set_ylabel(ylabel, fontsize=9, color=SECONDARY)
    axis.grid(True, color=GRID, linewidth=0.6)
    axis.set_axisbelow(True)
    axis.tick_params(colors=MUTED, labelsize=8, length=0)
    for side in ("top", "right"):
        axis.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        axis.spines[side].set_color(AXIS)


def main() -> None:
    store, out = Path(sys.argv[1]), Path(sys.argv[2])
    group = sys.argv[3] if len(sys.argv) > 3 else "vessel28"
    runs = load(store, group)
    if not runs:
        sys.exit(f"no finished runs in group {group}")

    print(
        "| Run | Start | Seed | Chosen epoch | Val AUC | Test AUC | Test accuracy |\n"
        "|---|---|---|---|---|---|---|"
    )
    for run in runs:
        r = run["result"]
        print(
            f"| {run['name']} | {ARMS[run['arm']][1]} | {run['seed']} | {r['epoch']} | "
            f"{r['val_auc']:.3f} | {r['test_auc']:.3f} | {r['test_acc']:.3f} |"
        )
    for arm, (_, label) in ARMS.items():
        values = [run["result"]["test_auc"] for run in runs if run["arm"] == arm]
        if values:
            spread = f", range {min(values):.3f} to {max(values):.3f}" if len(values) > 1 else ""
            print(f"\n{label}: {len(values)} run(s), mean test AUC {np.mean(values):.3f}{spread}")

    figure, (left, middle, right) = plt.subplots(1, 3, figsize=(15, 4.6), facecolor=SURFACE)
    style(left, "Validation AUC by epoch", "epoch", "validation AUC")
    for run in runs:
        colour = ARMS[run["arm"]][0]
        xs = [row["epoch"] for row in run["epochs"]]
        ys = [row["val/auc"] for row in run["epochs"]]
        left.plot(xs, ys, color=colour, linewidth=2, alpha=0.85)
        left.scatter(
            [run["result"]["epoch"]],
            [run["result"]["val_auc"]],
            s=46,
            color=colour,
            edgecolors=SURFACE,
            linewidths=2,
            zorder=3,
        )
    left.set_ylim(0.3, 1.0)
    left.annotate(
        "dot: the epoch chosen",
        xy=(0.98, 0.04),
        xycoords="axes fraction",
        ha="right",
        fontsize=8,
        color=MUTED,
    )

    style(middle, "Test AUC at the chosen epoch", "", "test AUC")
    for index, (arm, (colour, _)) in enumerate(ARMS.items()):
        values = [run["result"]["test_auc"] for run in runs if run["arm"] == arm]
        if not values:
            continue
        offsets = np.linspace(-0.08, 0.08, len(values)) if len(values) > 1 else [0.0]
        middle.scatter(
            index + np.asarray(offsets),
            values,
            s=70,
            color=colour,
            edgecolors=SURFACE,
            linewidths=2,
            zorder=3,
        )
        middle.hlines(np.mean(values), index - 0.22, index + 0.22, color=colour, linewidth=2)
        middle.annotate(
            f"mean {np.mean(values):.3f}",
            xy=(index + 0.26, np.mean(values)),
            va="center",
            fontsize=9,
            color=INK,
        )
    for name, value in PUBLISHED:
        middle.axhline(value, color=AXIS, linewidth=1, zorder=1)
        # Published values are named at the left edge, clear of the runs' own labels on the right.
        middle.annotate(
            f"published: {name} {value:.3f}",
            xy=(-0.47, value),
            va="bottom",
            ha="left",
            fontsize=8,
            color=MUTED,
        )
    middle.set_xticks(
        range(len(ARMS)), [label for _, label in ARMS.values()], fontsize=9, color=INK
    )
    middle.set_xlim(-0.5, 1.65)
    lowest = min(run["result"]["test_auc"] for run in runs)
    middle.set_ylim(min(0.8, lowest - 0.03), 0.96)
    middle.grid(axis="x", visible=False)

    style(
        right,
        "ROC on the test split (382 volumes, 43 with an aneurysm)",
        "false positive rate",
        "true positive rate",
    )
    right.plot([0, 1], [0, 1], color=AXIS, linewidth=1)
    for run in runs:
        fpr, tpr = roc(run["test_scores"], run["test_labels"])
        right.plot(fpr, tpr, color=ARMS[run["arm"]][0], linewidth=2, alpha=0.85)
    right.set_xlim(0, 1)
    right.set_ylim(0, 1.01)

    handles = [
        plt.Line2D([], [], color=colour, linewidth=2, label=label)
        for colour, label in ARMS.values()
    ]
    figure.legend(
        handles=handles, loc="upper right", ncol=2, frameon=False, fontsize=9, labelcolor=INK
    )
    seeds = sorted({run["seed"] for run in runs})
    figure.suptitle(
        f"VesselMNIST3D at 28 voxels: ResNet-18 with ACS convolutions, {len(runs)} runs, "
        f"seeds {seeds}",
        x=0.01,
        ha="left",
        fontsize=12,
        color=INK,
    )
    figure.tight_layout(rect=(0, 0, 1, 0.93))
    out.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(out, dpi=150, facecolor=SURFACE)
    print(f"\nfigure: {out.name}")


if __name__ == "__main__":
    main()
