"""Summarize and compare nuclei U-Net runs as a Markdown table with cautions.

Usage:
    python summarize.py RUN [RUN ...]
"""

from __future__ import annotations

import argparse
import math
import statistics
from typing import Any

from training_tracker.store.compare import backend_label, compare, summarize, timing_breakdown
from training_tracker.store.reader import RunReader, find_run

HEADERS = [
    "Run",
    "Backend",
    "Framework",
    "Device",
    "Epochs",
    "Final val/dice",
    "Best val/dice",
    "Median train/images_per_s",
    "Profiled step (ms)",
    "Compute share",
    "Wall step (ms)",
    "Peak GPU memory",
    "Flags",
]


def _resolve(ref: str) -> RunReader:
    try:
        return find_run(ref)
    except LookupError as exc:
        raise SystemExit(f"tt: {exc}") from None


def _md_cell(value: Any) -> str:
    return " ".join(str(value).split()).replace("|", "\\|")


def _format_peak_gpu_memory(peaks: dict[str, Any]) -> str:
    parts: list[str] = []
    if isinstance(peaks.get("gpu/torch_peak_mb"), (int, float)):
        parts.append(f"{peaks['gpu/torch_peak_mb']:.0f} MB (torch)")
    if isinstance(peaks.get("proc/vram_mb"), (int, float)):
        parts.append(f"{peaks['proc/vram_mb']:.0f} MB (proc)")
    elif isinstance(peaks.get("gpu/vram_used_mb"), (int, float)):
        parts.append(f"{peaks['gpu/vram_used_mb']:.0f} MB (adapter)")
    return ", ".join(parts) if parts else "-"


def _build_row(reader: RunReader) -> list[str]:
    summary = summarize(reader)
    timing = timing_breakdown(reader)
    name = str(summary.get("name") or summary["id"])
    framework = str(summary.get("framework") or "-")
    device = str(summary.get("device_name") or "-")
    flags = ", ".join(summary.get("flags") or []) or "-"

    is_mixed = bool(timing.get("mixed_backends")) or summary.get("backend_status") == "mixed"
    if is_mixed:
        return [
            name,
            "not comparable: changed backend during the run",
            framework,
            device,
            "-",
            "-",
            "-",
            "-",
            "-",
            "-",
            "-",
            "-",
            flags,
        ]

    series = reader.series(["val/dice", "train/images_per_s", "epoch"])
    dice_points = series.get("val/dice", [])
    epoch_points = series.get("epoch", [])
    ips_values = [v for _, _, v in series.get("train/images_per_s", []) if math.isfinite(v)]

    if dice_points:
        epochs_completed = str(len(dice_points))
        last_dice = dice_points[-1][2]
        final_dice = f"{last_dice:.4f}" if math.isfinite(last_dice) else str(last_dice)
        finite_dice = [v for _, _, v in dice_points if math.isfinite(v)]
        best_dice = f"{max(finite_dice):.4f}" if finite_dice else "-"
    else:
        epochs_completed = str(int(epoch_points[-1][2])) if epoch_points else "-"
        final_dice = "-"
        best_dice = "-"

    median_ips = f"{statistics.median(ips_values[1:]):.1f}" if len(ips_values) > 1 else "-"

    total_s = timing.get("total")
    profiled_ms = f"{total_s * 1000:.2f}" if total_s is not None else "-"
    compute_s = (timing.get("phases") or {}).get("compute")
    compute_share = (
        f"{100.0 * compute_s / total_s:.1f}%"
        if compute_s is not None and total_s is not None and total_s > 0
        else "-"
    )
    wall_s = timing.get("step_time_unprofiled")
    wall_ms = f"{wall_s * 1000:.2f}" if wall_s is not None else "-"
    # A run on the CPU still records what other programs hold on the GPU; leave the cell empty.
    on_cpu = summary.get("backend") == "cpu"
    peak_mem = "-" if on_cpu else _format_peak_gpu_memory(summary.get("peaks") or {})

    return [
        name,
        backend_label(summary, short=True),
        framework,
        device,
        epochs_completed,
        final_dice,
        best_dice,
        median_ips,
        profiled_ms,
        compute_share,
        wall_ms,
        peak_mem,
        flags,
    ]


def _format_table(headers: list[str], rows: list[list[str]]) -> str:
    lines = [
        "| " + " | ".join(_md_cell(h) for h in headers) + " |",
        "| " + " | ".join("---" for _ in headers) + " |",
    ]
    for row in rows:
        lines.append("| " + " | ".join(_md_cell(cell) for cell in row) + " |")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Print a Markdown comparison summary for nuclei U-Net runs."
    )
    parser.add_argument("runs", nargs="+", metavar="RUN", help="Run ids or names.")
    args = parser.parse_args(argv)

    readers = [_resolve(ref) for ref in args.runs]
    rows = [_build_row(reader) for reader in readers]
    print(_format_table(HEADERS, rows))

    comparison = compare(readers)
    cautions = comparison.get("cautions") or []
    print()
    if cautions:
        for caution in cautions:
            print(f"- {caution['run']} ({caution['section']}): {caution['text']}")
        print("Not a clean comparison: resolve or explicitly accept the cautions above.")
    else:
        print("No cautions.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
