"""The arithmetic of a search for hyperparameters. Standard library only.

A search here trains several candidates in stages. Every candidate trains to a cut (a number
of epochs), the best continue from their checkpoints to the next cut, and so on to the end.
This module holds what can be computed from the records alone: how much runs differ by their
seed (`noise`), which candidates to try (`parse_space`, `sample_space`), which to keep
(`keep_counts`, `rank`), how much work a search is (`stages`, `forecast`) and what it found
(`report`). Starting and resuming runs is `launcher/sweep.py`.

Two numbers recur and are named once:

- The *spread* at an epoch is the standard deviation of the metric over runs that differ
  only in their seed.
- A difference between two single runs *stands clear* of the spread when it is larger than
  `CLEAR` times the spread: two standard deviations of a difference of two runs.
"""

from __future__ import annotations

import math
import random
import statistics
from collections.abc import Sequence
from typing import Any

from .reader import RunReader

__all__ = [
    "CLEAR",
    "chance_by_seeds_alone",
    "earliest_clear",
    "evaluations",
    "fitting",
    "forecast",
    "format_value",
    "keep_counts",
    "learning_rate",
    "noise",
    "parse_space",
    "rank",
    "report",
    "sample_space",
    "stages",
    "timing",
]

CLEAR = 2 * math.sqrt(2)

# How often two single runs differ by more than CLEAR times the *measured* spread through
# their seeds alone. The spread comes from a handful of runs, so the difference divided by
# it follows Student's t with one degree of freedom fewer than the runs, not the normal
# curve: with three runs the chance is about one in five, not one in twenty. Each value is
# the two-sided tail of t beyond 2 for that many runs.
_CHANCE_BEYOND_CLEAR = {
    2: 0.295,
    3: 0.184,
    4: 0.139,
    5: 0.116,
    6: 0.102,
    7: 0.092,
    8: 0.086,
    9: 0.081,
    10: 0.077,
}


def chance_by_seeds_alone(runs: int) -> float | None:
    """The chance that two equal configurations differ by more than `CLEAR` times the spread.

    `runs` is how many runs the spread was measured from. None for fewer than two, which
    give no spread at all.
    """
    if runs < 2:
        return None
    if runs in _CHANCE_BEYOND_CLEAR:
        return _CHANCE_BEYOND_CLEAR[runs]
    # Beyond the table the tail closes on the normal curve's 0.0455 roughly as 1 / (runs - 1).
    return 0.0455 + 0.31 / (runs - 1)


# With few runs the spread is itself uncertain. For n runs, the true spread lies between
# these multiples of the measured one in 95 cases of 100, if the scores are roughly normal
# (from the chi-squared distribution with n - 1 degrees of freedom).
_SPREAD_RANGE = {
    2: (0.45, 31.9),
    3: (0.52, 6.3),
    4: (0.57, 3.7),
    5: (0.60, 2.9),
    6: (0.62, 2.5),
    7: (0.64, 2.2),
    8: (0.66, 2.0),
    9: (0.68, 1.9),
    10: (0.69, 1.8),
}


def evaluations(reader: RunReader, metric: str) -> list[tuple[int, float, float]]:
    """`(step, time, value)` for each time the run logged `metric`, in order."""
    return reader.series([metric]).get(metric, [])


# --- how much runs differ by their seed -----------------------------------------------


def noise(readers: Sequence[RunReader], metric: str) -> dict[str, Any]:
    """The spread of `metric` between runs that differ only in their seed, at each evaluation.

    The k-th evaluation of one run is set beside the k-th of the others, so the runs must
    evaluate on the same schedule; a note says when their steps disagree. Raises ValueError
    with fewer than two runs, or when a run never logged the metric.
    """
    if len(readers) < 2:
        raise ValueError("the spread between seeds needs at least two runs")
    series = []
    for reader in readers:
        points = evaluations(reader, metric)
        if not points:
            known = ", ".join(sorted(reader.series())) or "none"
            raise ValueError(f"{reader.id} never logged {metric!r} (it logged: {known})")
        series.append(points)
    count = min(len(points) for points in series)
    notes = []
    if any(len(points) != count for points in series):
        notes.append(
            f"the runs logged {metric} a different number of times; the first {count} are used"
        )
    if any(points[k][0] != series[0][k][0] for points in series for k in range(count)):
        notes.append(
            "the runs did not evaluate at the same steps; evaluations are matched in order"
        )
    low, high = _SPREAD_RANGE.get(len(readers), _SPREAD_RANGE[10] if len(readers) > 10 else None)
    notes.append(
        f"from {len(readers)} runs the spread is known roughly: the true figure is probably "
        f"between {low} and {high} times the one given"
    )
    rows = []
    for k in range(count):
        values = [points[k][2] for points in series]
        rows.append(
            {
                "evaluation": k + 1,
                "step": series[0][k][0],
                "mean": statistics.fmean(values),
                "spread": statistics.stdev(values),
                "values": values,
            }
        )
    seeds = [(reader.provenance().get("seed") or {}).get("value") for reader in readers]
    if len({str(seed) for seed in seeds}) < len(seeds):
        notes.append("some of the runs recorded the same seed, or none: check that they differ")
    return {
        "metric": metric,
        "runs": [reader.id for reader in readers],
        "seeds": seeds,
        "evaluations": rows,
        "notes": notes,
    }


def earliest_clear(measured: dict[str, Any], difference: float) -> int | None:
    """The first evaluation from which `difference` stands clear of the spread to the end.

    None when it does not at the last evaluation. An evaluation in the middle where the
    spread is small does not count if a later one is noisy again.
    """
    rows = measured["evaluations"]
    found = None
    for row in reversed(rows):
        if abs(difference) > CLEAR * row["spread"]:
            found = row["evaluation"]
        else:
            break
    return found


# --- which candidates to try -----------------------------------------------------------


def parse_space(text: str) -> tuple[str, dict[str, Any]]:
    """`lr=log:1e-4:1e-2` -> ("lr", {"kind": "log", "low": 1e-4, "high": 1e-2}).

    The kinds: `float:LOW:HIGH`, `log:LOW:HIGH` (uniform in the logarithm, for rates),
    `int:LOW:HIGH` (both ends included) and `choice:A,B,C`.
    """
    key, sep, rest = text.partition("=")
    key = key.strip()
    kind, _, body = rest.partition(":")
    if not sep or not key or not body:
        raise ValueError(f"expected KEY=KIND:..., got {text!r}")
    if kind == "choice":
        values = [value for value in body.split(",") if value]
        if len(values) < 2:
            raise ValueError(f"{text!r}: a choice needs two values or more")
        return key, {"kind": "choice", "values": values}
    if kind not in ("float", "log", "int"):
        raise ValueError(f"{text!r}: the kind is float, log, int or choice, not {kind!r}")
    try:
        low_text, high_text = body.split(":")
        low, high = (
            (int(low_text), int(high_text))
            if kind == "int"
            else (
                float(low_text),
                float(high_text),
            )
        )
    except ValueError:
        raise ValueError(f"{text!r}: expected {kind}:LOW:HIGH with two numbers") from None
    # float() also reads inf, nan and 1e400. Drawn between such ends, every value is inf or
    # nan, and each trial would train with it. int() reads none of them.
    if kind != "int" and not (math.isfinite(low) and math.isfinite(high)):
        raise ValueError(f"{text!r}: LOW and HIGH must be finite numbers")
    if not low < high or (kind == "log" and low <= 0):
        raise ValueError(
            f"{text!r}: LOW must be below HIGH" + (", and above 0" if kind == "log" else "")
        )
    # A value is drawn as LOW + (HIGH - LOW) * a fraction: ends as far apart as -1e308 and
    # 1e308 make that width inf, and every value drawn inf as well.
    if kind != "int" and not math.isfinite(high - low):
        raise ValueError(f"{text!r}: HIGH - LOW must be a finite number")
    return key, {"kind": kind, "low": low, "high": high}


def format_value(value: Any) -> str:
    """A sampled value as it is passed on the command line."""
    return f"{value:.6g}" if isinstance(value, float) else str(value)


def sample_space(space: dict[str, dict[str, Any]], count: int, seed: int = 0) -> list[dict]:
    """`count` candidates drawn independently from the space, the same for the same seed."""
    rng = random.Random(seed)
    candidates = []
    for _ in range(count):
        params = {}
        for key, spec in space.items():
            if spec["kind"] == "choice":
                value: Any = rng.choice(spec["values"])
            elif spec["kind"] == "int":
                value = rng.randint(spec["low"], spec["high"])
            elif spec["kind"] == "log":
                value = math.exp(rng.uniform(math.log(spec["low"]), math.log(spec["high"])))
            else:
                value = rng.uniform(spec["low"], spec["high"])
            params[key] = format_value(value)
        candidates.append(params)
    return candidates


# --- which to keep ---------------------------------------------------------------------


def keep_counts(candidates: int, cuts: Sequence[int], keep: Sequence[int] = ()) -> list[int]:
    """How many candidates continue after each cut.

    `keep` gives the count for the first cuts; each cut after those keeps the best third of
    what the one before kept, rounded up. No cut keeps more than reached it, or fewer than 1.
    """
    if any(count < 1 for count in keep):
        raise ValueError("a cut keeps at least one candidate")
    if len(keep) > len(cuts):
        raise ValueError(f"{len(keep)} keep counts were given for {len(cuts)} cut(s)")
    counts, alive = [], candidates
    for index in range(len(cuts)):
        wanted = keep[index] if index < len(keep) else math.ceil(alive / 3)
        alive = max(1, min(alive, wanted))
        counts.append(alive)
    return counts


def rank(values: dict[Any, float | None], mode: str) -> list[Any]:
    """The keys best first. A candidate with no finite value comes last; ties keep their order."""
    scored = [key for key, value in values.items() if value is not None and math.isfinite(value)]
    scored.sort(key=lambda key: values[key], reverse=mode == "max")
    return scored + [key for key in values if key not in scored]


# --- how much work it is ----------------------------------------------------------------


def stages(
    candidates: int,
    cuts: Sequence[int],
    keep: Sequence[int],
    epochs: int,
    confirm_seeds: int = 0,
    audit: int = 0,
) -> list[dict[str, Any]]:
    """The stages of a search: how many runs each has and how many epochs each of them trains.

    `keep` is what `keep_counts` returned, and `epochs` the full length of one training.
    """
    if list(cuts) != sorted(set(cuts)) or (cuts and cuts[0] < 1):
        raise ValueError("cuts must be whole numbers of epochs, each larger than the last")
    if cuts and cuts[-1] >= epochs:
        raise ValueError(
            f"the last cut ({cuts[-1]}) must come before the end of training ({epochs} epochs)"
        )
    result, alive, reached = [], candidates, 0
    for cut, kept in zip(cuts, keep, strict=True):
        result.append(
            {
                "name": f"to epoch {cut}",
                "runs": alive,
                "epochs": cut - reached,
                "resumed": reached > 0,
            }
        )
        alive, reached = kept, cut
    result.append(
        {
            "name": f"to the end (epoch {epochs})",
            "runs": alive,
            "epochs": epochs - reached,
            "resumed": reached > 0,
        }
    )
    if audit and cuts:
        cut_first = candidates - keep[0]
        result.append(
            {
                "name": "audit: cut candidates trained on",
                "runs": min(audit, cut_first),
                "epochs": epochs - cuts[0],
                "resumed": True,
            }
        )
    if confirm_seeds:
        result.append(
            {
                "name": "the best again on new seeds",
                "runs": confirm_seeds,
                "epochs": epochs,
                "resumed": False,
            }
        )
    return [stage for stage in result if stage["runs"] > 0]


def timing(reader: RunReader, metric: str) -> dict[str, Any]:
    """What a run measured about its own pace: seconds for an epoch, and for getting started.

    An epoch is the time between two evaluations of `metric`, which holds the training, the
    evaluation and the checkpoint: the median of them, the first left out. The start is what
    the first evaluation took beyond that: starting the process, loading the data, the first
    epoch's slower steps. A resumed stage pays it again.
    """
    points = evaluations(reader, metric)
    if not points:
        raise ValueError(f"{reader.id} never logged {metric!r}, so its pace cannot be read")
    started = reader.status().get("started_at") or reader.meta().get("created")
    times = [t for _, t, _ in points]
    gaps = [later - earlier for earlier, later in zip(times, times[1:], strict=False)]
    gaps = [gap for gap in gaps if gap > 0]
    first = times[0] - started if isinstance(started, (int, float)) else None
    if gaps:
        epoch = statistics.median(gaps)
    elif first is not None and first > 0:
        epoch = first
    else:
        raise ValueError(f"{reader.id} has too few evaluations of {metric!r} to time an epoch")
    sizes = [c.get("size") for c in reader.checkpoints() if isinstance(c.get("size"), int)]
    return {
        "run": reader.id,
        "epochs": len(points),
        "epoch_seconds": epoch,
        "start_seconds": max(0.0, first - epoch) if first is not None else 0.0,
        "checkpoint_bytes": max(sizes) if sizes else None,
        "checkpoints_kept": len(sizes),
    }


def forecast(
    work: Sequence[dict[str, Any]],
    pace: dict[str, Any],
    epochs: int,
    checkpoints_per_run: int = 3,
) -> dict[str, Any]:
    """Time, work and disk for the stages of a search, from one run's measured pace."""
    seconds = 0.0
    trained = 0
    for stage in work:
        each = pace["start_seconds"] + stage["epochs"] * pace["epoch_seconds"]
        stage["seconds"] = stage["runs"] * each
        seconds += stage["seconds"]
        trained += stage["runs"] * stage["epochs"]
    new_runs = sum(stage["runs"] for stage in work if not stage["resumed"])
    size = pace.get("checkpoint_bytes")
    # What it is set against: every candidate trained to the end, and the best again on the
    # same number of seeds. The runs that start afresh are the candidates and those repeats.
    plain = new_runs
    return {
        "stages": list(work),
        "seconds": seconds,
        "epochs": trained,
        "full_runs": trained / epochs,
        "grid_seconds": plain * (pace["start_seconds"] + epochs * pace["epoch_seconds"]),
        "grid_full_runs": plain,
        # Every run of the search keeps its checkpoints until `tt gc` or `tt rm` removes them.
        "disk_bytes": None if size is None else new_runs * checkpoints_per_run * size,
        "runs": new_runs,
    }


def fitting(
    limit_seconds: float,
    pace: dict[str, Any],
    cuts: Sequence[int],
    keep: Sequence[int],
    epochs: int,
    confirm_seeds: int,
    audit: int,
    most: int,
) -> int:
    """The largest number of candidates, up to `most`, whose search fits in the time. 0 if none."""
    for count in range(most, 0, -1):
        kept = keep_counts(count, cuts, keep)
        work = stages(count, cuts, kept, epochs, confirm_seeds, audit)
        if forecast(work, pace, epochs)["seconds"] <= limit_seconds:
            return count
    return 0


# --- the learning rate at a cut ---------------------------------------------------------


def learning_rate(reader: RunReader) -> dict[str, Any] | None:
    """What the run logged of its learning rate so far: the last value, the peak, and whether
    it was still rising. None when it logged none (under `lr`, or a name that ends in `/lr`)."""
    series = reader.series()
    names = [name for name in ("lr", "train/lr") if name in series] or sorted(
        name for name in series if name.endswith("/lr")
    )
    if not names or not series[names[0]]:
        return None
    values = [value for _, _, value in series[names[0]]]
    last, peak = values[-1], max(values)
    middle = values[(len(values) - 1) // 2]
    return {
        "metric": names[0],
        "last": last,
        "peak": peak,
        # Still climbing through the second half of what was logged: a warm-up not yet over.
        "rising": last >= peak and last > middle * (1 + 1e-9) and len(values) > 1,
    }


# --- what a search found ----------------------------------------------------------------


def _spread_at(measured: dict[str, Any] | None, epoch: int) -> float | None:
    if not measured:
        return None
    for row in measured["evaluations"]:
        if row["evaluation"] == epoch:
            return row["spread"]
    return None


def report(record: dict[str, Any], measured: dict[str, Any] | None = None) -> dict[str, Any]:
    """What a search's record says, as numbers and sentences.

    `record` is the search as `launcher/sweep.py` keeps it, and `measured` the seed noise of
    the starting configuration (`noise`), when there is one. With it each cut's margin, the
    gap between the last candidate kept and the first one cut, is set against the spread at
    that epoch. An evaluation is taken to be one epoch.
    """
    mode = record["mode"]
    sign = 1 if mode == "max" else -1
    candidates = record["candidates"]
    cuts_out = []
    # A sampler that proposes in batches cuts each batch by itself, so a cut is described
    # for each batch: a margin between candidates of two batches would mean nothing.
    batches = sorted({c.get("batch", 1) for c in candidates})
    for batch in batches:
        members = [c for c in candidates if c.get("batch", 1) == batch]
        for index, epoch in enumerate(record["cuts"]):
            there = [c for c in members if len(c["cuts"]) > index and c["cuts"][index] is not None]
            if not there:
                continue
            scored = {
                c["id"]: c["cuts"][index]["value"]
                for c in there
                if not c["cuts"][index].get("failed")
            }
            order = rank(scored, mode)
            kept = [key for key in order if _cut_of(candidates, key, index).get("kept")]
            dropped = [key for key in order if key not in kept]
            margin = None
            if kept and dropped and None not in (scored[kept[-1]], scored[dropped[0]]):
                margin = sign * (scored[kept[-1]] - scored[dropped[0]])
            spread = _spread_at(measured, epoch)
            rates = [
                c["cuts"][index]["lr"]
                for c in there
                if isinstance(c["cuts"][index].get("lr"), dict)
            ]
            cuts_out.append(
                {
                    "epoch": epoch,
                    "batch": batch,
                    "reached": len(there),
                    "kept": kept,
                    "cut": dropped,
                    "failed": [c["id"] for c in there if c["cuts"][index].get("failed")],
                    "margin": margin,
                    "spread": spread,
                    "clear": None if margin is None or spread is None else margin > CLEAR * spread,
                    "rising": sum(1 for rate in rates if rate.get("rising")),
                    "rates": len(rates),
                }
            )

    finished = {
        c["id"]: c["final"]["value"]
        for c in candidates
        # A candidate whose last stage failed keeps the score of the stage before it;
        # that is not a result, and it must not be named the winner.
        if c.get("final") and c["final"].get("value") is not None and not c["final"].get("failed")
    }
    order = rank(finished, mode)
    winner = order[0] if order else None
    sentences = []
    for entry in cuts_out:
        where = f"In batch {entry['batch']}, at" if len(batches) > 1 else "At"
        text = (
            f"{where} epoch {entry['epoch']} the cut kept {len(entry['kept'])} of "
            f"{entry['reached']}"
        )
        if entry["margin"] is not None:
            text += f"; the last one kept led the first one cut by {entry['margin']:.4g}"
            if entry["spread"] is not None:
                text += f", against a seed spread of {entry['spread']:.4g}: " + (
                    "clear of the noise"
                    if entry["clear"]
                    else "inside the noise, so which of the two was kept is partly luck"
                )
        sentences.append(text + ".")
        if entry["rates"] and entry["rising"] * 2 >= entry["rates"]:
            sentences.append(
                f"The learning rate was still rising at epoch {entry['epoch']} for "
                f"{entry['rising']} of {entry['rates']} candidates: that cut is inside the "
                "warm-up, where a score says little."
            )

    # What the first cut would have cost had it kept fewer: only candidates that were trained
    # to the end can say, which is the survivors and any that were audited.
    held = None
    if record["cuts"] and len(finished) > 1:
        at_cut = {
            key: _cut_of(candidates, key, 0).get("value")
            for key in finished
            if _cut_of(candidates, key, 0)
        }
        if len(at_cut) > 1:
            early = rank(at_cut, mode)
            held = {
                "finished": len(at_cut),
                "best_at_cut": early[0],
                "best_at_end": order[0],
                "same": early[0] == order[0],
                "lost": sign * (finished[order[0]] - finished[early[0]]),
            }
            if held["same"]:
                sentences.append(
                    f"Of the {held['finished']} candidates trained to the end, the best at the "
                    f"first cut (candidate {early[0]}) was also the best at the end."
                )
            else:
                sentences.append(
                    f"Of the {held['finished']} candidates trained to the end, the best at the "
                    f"first cut (candidate {early[0]}) finished {held['lost']:.4g} behind the "
                    f"best at the end (candidate {order[0]}): keeping one candidate at that "
                    "cut would have cost that much."
                )
    audited = [c for c in candidates if c.get("audit") and c["id"] in finished]
    for candidate in audited:
        place = order.index(candidate["id"]) + 1
        sentences.append(
            f"Audit: candidate {candidate['id']} was cut at epoch {record['cuts'][0]} and "
            f"trained on anyway. It finished at {finished[candidate['id']]:.4g}, place {place} "
            f"of {len(order)}"
            + (": the cut dropped the candidate that ends best." if place == 1 else ".")
        )

    confirmed = None
    repeats = [c for c in record.get("confirm", []) if c.get("value") is not None]
    if winner is not None and repeats:
        values = [finished[winner], *(c["value"] for c in repeats)]
        confirmed = {
            "candidate": winner,
            "values": values,
            "mean": statistics.fmean(values),
            "spread": statistics.stdev(values) if len(values) > 1 else None,
        }
        text = (
            f"The best candidate ({winner}) scored {finished[winner]:.4g}; with "
            f"{len(repeats)} more seed(s) its mean is {confirmed['mean']:.4g}"
        )
        if confirmed["spread"] is not None:
            text += f" with a spread of {confirmed['spread']:.4g}"
        if len(order) > 1:
            lead = sign * (confirmed["mean"] - finished[order[1]])
            text += (
                f". The runner-up (candidate {order[1]}) scored {finished[order[1]]:.4g} on "
                f"one seed, {abs(lead):.4g} {'behind' if lead >= 0 else 'ahead of'} that mean"
            )
        sentences.append(text + ".")
    elif winner is not None:
        sentences.append(
            f"The best candidate ({winner}) scored {finished[winner]:.4g} on one seed. Without "
            "more seeds it cannot be told from a lucky run."
        )
    return {
        "id": record["id"],
        "state": record["state"],
        "metric": record["metric"],
        "mode": mode,
        "cuts": cuts_out,
        "order": order,
        "final": finished,
        "winner": winner,
        "held": held,
        "confirmed": confirmed,
        "sentences": sentences,
    }


def _cut_of(candidates: Sequence[dict[str, Any]], key: Any, index: int) -> dict[str, Any]:
    for candidate in candidates:
        if candidate["id"] == key:
            entries = candidate["cuts"]
            return (entries[index] or {}) if len(entries) > index else {}
    return {}
