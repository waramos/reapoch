"""GPU energy, electricity cost and carbon account for a run. Standard library only."""

from __future__ import annotations

import csv
import itertools
import math
import statistics
from difflib import SequenceMatcher
from functools import lru_cache
from importlib import resources
from typing import Any

from .._util import decode_number
from .reader import RunReader, _number, without_aborted_resumes

_JOULES_PER_KWH = 3_600_000.0
# Samples further apart than this (or 5x the run's median interval) are treated
# as a gap in telemetry rather than integrated across.
_MIN_GAP_SECONDS = 10.0
_GAP_MEDIAN_FACTOR = 5.0
# Up to this many ordinary intervals is still one sampler's interval, taken a little late.
_JOIN_FACTOR = 1.5

CARBON_SOURCE = "Ember, Yearly Electricity Data"
CARBON_LICENCE = "CC BY 4.0"


@lru_cache(maxsize=1)
def carbon_table() -> tuple[dict[str, Any], ...]:
    """Load the bundled country carbon-intensity table from package data."""
    resource = resources.files("training_tracker.store").joinpath("data", "carbon_intensity.csv")
    rows: list[dict[str, Any]] = []
    with resource.open("r", encoding="utf-8", newline="") as handle:
        for raw in csv.DictReader(handle):
            rows.append(
                {
                    "iso3": raw["iso3"].strip().upper(),
                    "area": raw["area"].strip(),
                    "year": int(raw["year"]),
                    "g_co2e_per_kwh": float(raw["g_co2e_per_kwh"]),
                }
            )
    return tuple(rows)


def lookup_country(query: str) -> dict[str, Any]:
    """Look up a country by ISO 3166 alpha-3 code or exact English area name."""
    cleaned = query.strip()
    if not cleaned:
        raise ValueError("country cannot be empty")
    rows = carbon_table()
    code = cleaned.upper()
    for row in rows:
        if row["iso3"] == code:
            return dict(row)
    folded = cleaned.casefold()
    for row in rows:
        if row["area"].casefold() == folded:
            return dict(row)

    def _score(row: dict[str, Any]) -> float:
        area_cf = row["area"].casefold()
        # For a three-letter query, letters in the right place say more than letters
        # in common: GBX is nearer to GBR than to GAB.
        if len(code) == 3:
            code_score = sum(a == b for a, b in zip(code, row["iso3"], strict=False)) / 3
        else:
            code_score = SequenceMatcher(None, code, row["iso3"]).ratio()
        area_score = SequenceMatcher(None, folded, area_cf).ratio()
        bonus = 0.2 if folded in area_cf or area_cf in folded else 0.0
        return max(code_score, area_score) + bonus

    ranked = sorted(rows, key=lambda row: (-_score(row), row["area"]))
    suggestions = ", ".join(f"{row['area']} ({row['iso3']})" for row in ranked[:3])
    raise ValueError(f"unknown country {query!r}; close matches: {suggestions}")


def _validate_non_negative(name: str, value: float | None) -> float | None:
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a number")
    number = float(value)
    if not math.isfinite(number) or number < 0.0:
        raise ValueError(f"{name} must be a finite non-negative number")
    return number


class SessionsOverlap(ValueError):
    """Two sessions of one run are recorded over the same time."""


def training_stages(reader: RunReader) -> list[tuple[float, float]]:
    """Read complete training stretches, falling back when their history is incomplete."""
    try:
        return _training_stages(reader)
    except SessionsOverlap:
        return []


def _training_stages(reader: RunReader) -> list[tuple[float, float]]:
    stages = []
    start = None
    for event in without_aborted_resumes(reader.events()):
        kind = event.get("type")
        if kind not in ("run_start", "resume", "run_end"):
            continue
        stamp = event.get("t")
        if _number(stamp) is None:
            return []
        if kind in ("run_start", "resume"):
            if start is not None:
                return []
            start = stamp
        else:
            if start is None or stamp < start:
                return []
            stages.append((start, stamp))
            start = None
    if start is not None:
        if reader.state() != "running":
            return []
        import time

        stages.append((start, max(start, time.time())))
    # A clock set back between two processes can put a later session before an earlier
    # one. Apart, they are still two stretches; over the same time, nothing can be
    # assigned to either.
    stages.sort()
    if any(later < ended for (_, ended), (later, _) in itertools.pairwise(stages)):
        raise SessionsOverlap
    return stages


_SENSOR_NAMES = {
    "gpu_nvml": "NVML (NVIDIA)",
    "gpu_linux_amd": "amdgpu hwmon power file (Linux)",
    "gpu_adl": "ADL (Windows)",
}


def _asked_interval(reader: RunReader) -> float | None:
    """The sampling interval the run recorded in its provenance, or None."""
    try:
        value = reader.provenance()["settings"]["capture"]["telemetry_interval"]
    except (KeyError, TypeError):
        return None
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    return float(value) if math.isfinite(value) and value > 0 else None


def gpu_energy(reader: RunReader) -> dict[str, Any]:
    """Integrate `gpu/power_w` in `metrics/system.jsonl` using the trapezoid rule."""
    records = reader.system()
    samples: list[tuple[float, float]] = []
    sensors: set[str] = set()
    sample_sensors: list[tuple[float, str]] = []
    overlapping = False
    try:
        stretches = _training_stages(reader)
    except SessionsOverlap:
        stretches, overlapping = [], True
    for record in records:
        if not isinstance(record, dict):
            continue
        t = _number(decode_number(record.get("t")))
        metrics = record.get("m")
        if t is None or not isinstance(metrics, dict):
            continue
        w = _number(decode_number(metrics.get("gpu/power_w")))
        if w is None or w < 0.0:
            continue
        samples.append((t, w))
        source = record.get("sensor", "not recorded")
        label = _SENSOR_NAMES.get(source, source) if isinstance(source, str) else "not recorded"
        sensors.add(label)
        sample_sensors.append((t, label))

    if len(samples) < 2 or overlapping:
        if not records:
            reason = "no system telemetry samples were recorded"
        elif not samples:
            reason = "no gpu/power_w samples were recorded"
        elif len(samples) < 2:
            reason = "only one gpu/power_w sample was recorded; at least two are needed"
        else:
            # Without the stretches the samples would be summed as one session's, and the
            # time the two sessions share counted once: no total is better than that one.
            reason = (
                "two sessions of this run are recorded over the same time (a clock set "
                "back between them), so its samples cannot be assigned to either"
            )
        return {
            "sensor": ", ".join(sorted(sensors)) if sensors else "none",
            "stages": [],
            "measured": False,
            "status": "not measured",
            "reason": reason,
            "joules": None,
            "kwh": None,
            "samples": len(samples),
            "seconds_covered": None,
            "seconds_not_covered": None,
            "mean_watts": None,
            "peak_watts": None,
            "first_sample_t": None,
            "last_sample_t": None,
        }

    samples.sort(key=lambda pair: pair[0])
    # A later session begins with a process of its own and a sampler of its own: a pair of
    # samples with such a beginning between them may be the pause before it, and is left
    # out of what is ordinary. It is still measured time when it is no longer than a gap:
    # under the launcher the new sampler starts a little before the script says `resume`.
    resumes = [a for a, _ in stretches[1:]]

    # So is a pair with an earlier session's end between them: the next session's sampler
    # may take its first sample before the script says `resume`, and the pause would then
    # pass for an interval.
    ends = [b for _, b in stretches[:-1]]

    def out_of_a_session(t0: float, t1: float) -> bool:
        # A pair that ends exactly at the end is the session's own last interval.
        return any(t0 <= b < t1 for b in ends)

    def into_a_session(t0: float, t1: float) -> bool:
        return any(t0 < a <= t1 for a in resumes)

    def over_a_pause(t0: float, t1: float) -> bool:
        return into_a_session(t0, t1) or out_of_a_session(t0, t1)

    # A pair that begins in one session and ends in the next is two samplers' samples:
    # nothing was measured between them, however short the pause was beside the interval.
    pauses = [(b, a) for (_, b), (a, _) in itertools.pairwise(stretches)]

    def two_samplers(t0: float, t1: float) -> bool:
        # Two sessions that touch at one instant have no pause between them: a pair that
        # ends or begins at that instant lies inside one of them.
        return any(t0 <= b and a <= t1 and t0 < a and b < t1 for b, a in pauses)

    dts = [
        t1 - t0
        for (t0, _), (t1, _) in itertools.pairwise(samples)
        if t1 > t0 and not over_a_pause(t0, t1)
    ]
    # The lower of the two middle values: with few samples, the mean of an ordinary
    # interval and a gap would make the gap itself look ordinary.
    median_dt = statistics.median_low(dts) if dts else 0.0
    # A single interval cannot say what is ordinary: two samples an hour apart have an
    # hour as their median. Then the interval the run asked for is used, when it was
    # recorded. With more, what was observed stands: a sampler may run slower than it was
    # asked to, and its samples are still one unbroken record.
    asked = _asked_interval(reader) if len(dts) < 2 else None
    gap_limit = max(_MIN_GAP_SECONDS, _GAP_MEDIAN_FACTOR * (asked or median_dt))
    # A pair that reaches into a later session is one measurement only when it is an
    # ordinary interval: the new sampler's own first one. A longer pair begins with the
    # sampler of the session before, which went on a little after its run ended. The same
    # for a pair that reaches out of an earlier session: a longer one ends with a sample
    # the next session's sampler took before its script said `resume`.
    join_limit = _JOIN_FACTOR * (asked or median_dt)

    price_samples = []
    grid_samples = []
    joules = 0.0
    seconds_covered = 0.0
    seconds_not_covered = 0.0
    stage_joules = [0.0 for _ in stretches]
    stage_seconds = [0.0 for _ in stretches]
    for (t0, w0), (t1, w1) in itertools.pairwise(samples):
        dt = t1 - t0
        if dt <= 0.0:
            continue
        # A pair of samples that reaches past the start or the end of a training stretch
        # counts for the part inside it, with the power between the two taken as a straight
        # line. Leaving such a pair out lost up to a sampling interval at each end of a
        # stretch, which is most of a run that lasts a few seconds.
        parts = (
            [(i, max(t0, a), min(t1, b)) for i, (a, b) in enumerate(stretches)]
            if stretches
            else [(None, t0, t1)]
        )
        for stage, s0, s1 in parts:
            span = s1 - s0
            if span <= 0.0:
                continue
            apart = two_samplers(t0, t1) or (over_a_pause(t0, t1) and dt > join_limit)
            if dt > gap_limit or apart:
                seconds_not_covered += span
                continue
            p0 = w0 + (w1 - w0) * (s0 - t0) / dt
            p1 = w0 + (w1 - w0) * (s1 - t0) / dt
            amount = 0.5 * (p0 + p1) * span
            seconds_covered += span
            joules += amount
            grid_samples.append((s0, s1, p0, p1))
            # The same stretches as the grid account: a price is applied to the time
            # it covers, so the energy is divided where the price changes.
            price_samples.append((s0, s1, p0, p1))
            if stage is not None:
                stage_joules[stage] += amount
                stage_seconds[stage] += span

    peak_watts = max(w for _, w in samples)
    mean_watts = (
        joules / seconds_covered
        if seconds_covered > 0.0
        else sum(w for _, w in samples) / len(samples)
    )
    return {
        "_price_samples": price_samples,
        "_grid_samples": grid_samples,
        "sensor": ", ".join(sorted(sensors)),
        "stages": [
            {
                "started_at": a,
                "ended_at": b,
                "joules": j,
                "kwh": j / _JOULES_PER_KWH,
                "sensor": ", ".join(sorted({label for t, label in sample_sensors if a <= t <= b}))
                or "none",
                "seconds_covered": seconds,
            }
            for (a, b), j, seconds in zip(stretches, stage_joules, stage_seconds, strict=True)
        ],
        "measured": True,
        "status": "measured",
        "reason": None,
        "joules": joules,
        "kwh": joules / _JOULES_PER_KWH,
        "samples": len(samples),
        "seconds_covered": seconds_covered,
        "seconds_not_covered": seconds_not_covered,
        "mean_watts": mean_watts,
        "peak_watts": peak_watts,
        "first_sample_t": samples[0][0],
        "last_sample_t": samples[-1][0],
    }


def _combine_labels(*parts: str | None) -> str | None:
    unique: list[str] = []
    for part in parts:
        if part and part not in unique:
            unique.append(part)
    return " + ".join(unique) if unique else None


def energy_account(
    gpu_or_reader: dict[str, Any] | RunReader,
    *,
    other_watts: float | None = None,
    price_per_kwh: float | None = None,
    currency: str | None = None,
    country: str | None = None,
    g_co2e_per_kwh: float | None = None,
    price_source: str = "",
    price_adder_per_kwh: float | None = None,
    region: str | None = None,
    live: bool = False,
    reader: RunReader | None = None,
    location_override: bool = False,
    intensity_override: bool = False,
    suppress_region_price: bool = False,
) -> dict[str, Any]:
    """Turn GPU energy into a full energy, cost and carbon account with provenance labels."""
    from . import grid, regions

    if isinstance(gpu_or_reader, RunReader):
        reader = gpu_or_reader
    gpu = gpu_energy(gpu_or_reader) if isinstance(gpu_or_reader, RunReader) else dict(gpu_or_reader)
    settings_from = "option" if location_override or intensity_override else "configuration"
    region_here, region_from_run = region, False
    if reader is not None and not location_override:
        recorded = reader.grid()
        if (
            isinstance(recorded, dict)
            and recorded.get("schema_version") in (1, 2)
            and isinstance(recorded.get("settings"), dict)
        ):
            stored = recorded["settings"]
            region, country = stored.get("region"), stored.get("country")
            # A bundle can hold anything here, and what is not text names no place.
            region = region if isinstance(region, str) else None
            country = country if isinstance(country, str) else None
            settings_from = "option" if intensity_override else "run"
            region_from_run = True
    plan = None
    region_problem = None
    if region or country:
        try:
            plan = regions.resolve(region or country)
        except ValueError as exc:
            if not region:
                raise
            region_problem = str(exc)
    ignored_country = bool(plan and region and country)
    from_region = bool(plan and plan["price"] and not price_source and not suppress_region_price)
    # Prices are fetched for a region somebody here picked. One that came with another
    # person's run is not, or looking at that run would send a request nobody asked for.
    # Nor does one picked here that has no price zone ask for prices.
    region_unasked = False
    if from_region and region_from_run and reader.is_imported():
        try:
            region_unasked = not (region_here and regions.resolve(region_here)["price"])
        except ValueError:
            region_unasked = True
    if region_unasked:
        from_region = False
    if from_region:
        price_source = plan["price"]["source"]
    other_w = _validate_non_negative("other_watts", other_watts)
    price = _validate_non_negative("price_per_kwh", price_per_kwh)
    adder = _validate_non_negative("price_adder_per_kwh", price_adder_per_kwh)
    manual_intensity = _validate_non_negative("g_co2e_per_kwh", g_co2e_per_kwh)
    currency_text = (currency or "").strip()
    country_text = (country or "").strip()
    if plan:
        country_text = plan["carbon"]["yearly"]["source"].split(":", 1)[1]

    table_entry: dict[str, Any] | None = None
    intensity: float | None = None
    intensity_label: str | None = None
    if manual_intensity is not None:
        intensity = manual_intensity
        intensity_label = "entered"
    elif country_text:
        table_entry = lookup_country(country_text)
        intensity = table_entry["g_co2e_per_kwh"]
        intensity_label = "table"

    measured = bool(gpu.get("measured"))
    seconds_covered = gpu.get("seconds_covered")
    other_joules = (
        other_w * seconds_covered
        if (measured and other_w is not None and seconds_covered is not None)
        else None
    )
    other_kwh = other_joules / _JOULES_PER_KWH if other_joules is not None else None
    total_joules = (
        gpu["joules"] + other_joules
        if (measured and other_joules is not None and gpu.get("joules") is not None)
        else None
    )
    total_kwh = total_joules / _JOULES_PER_KWH if total_joules is not None else None

    accounted_kwh = total_kwh if total_kwh is not None else (gpu.get("kwh") if measured else None)
    cost = accounted_kwh * price if (accounted_kwh is not None and price is not None) else None
    live_price = None
    if price_source and measured:
        from .prices import price_samples

        samples = [
            (a, b, p0 + (other_w or 0), p1 + (other_w or 0))
            for a, b, p0, p1 in gpu.get("_price_samples", [])
        ]
        live_price = price_samples(samples, price_source, price, currency_text or None, adder)
        if from_region:
            live_price["from_region"] = True
        cost = live_price["cost"]
        price = live_price["mean_price_per_kwh"]
        currency_text = live_price["currency"] or ""
    grid_account = (
        grid.account(
            plan,
            accounted_kwh,
            settings_from,
            live,
            manual_intensity,
            [
                (a, b, p0 + (other_w or 0), p1 + (other_w or 0))
                for a, b, p0, p1 in gpu.get("_grid_samples", [])
            ],
        )
        if plan
        else None
    )
    if (
        manual_intensity is None
        and grid_account
        and grid_account["mix"].get("live_fraction", 0) >= 0.5
    ):
        intensity = grid_account["emissions"]["g_co2e_per_kwh"]
        intensity_label = "live"
    co2e_g = (
        accounted_kwh * intensity if (accounted_kwh is not None and intensity is not None) else None
    )

    for name, entered, values in (
        ("other_watts", other_w, (other_joules, total_joules)),
        ("price_per_kwh", price, (cost,)),
        ("g_co2e_per_kwh", manual_intensity, (co2e_g,)),
    ):
        if entered is not None and any(v is not None and not math.isfinite(v) for v in values):
            raise ValueError(f"{name} is too large for this run's energy calculation")

    hints: list[str] = []
    if region_problem:
        hints.append(region_problem)
    if ignored_country:
        hints.append("energy.country is ignored in favour of energy.region.")
    if region_unasked:
        hints.append(
            "The region came with this run from another machine, so no price was fetched for "
            "it (tt energy RUN --region CODE fetches one)."
        )
    if (
        reader is not None
        and settings_from == "configuration"
        and (plan is not None or price is not None)
        and reader.is_imported()
    ):
        # Runs pulled from rented machines in two American states were accounted, without a
        # word, with the region of the desk they were pulled to (2026-11-18).
        hints.append(
            "This run was recorded on another machine: the region and the price are this "
            "machine's settings, which may not be where it ran (tt energy RUN --region CODE)."
        )
    if other_w is None:
        hints.append("Rest of machine: not included (set energy.other_watts to add an estimate).")
    if price is None:
        hints.append("Electricity cost: not computed (set energy.price_per_kwh to estimate cost).")
    elif not currency_text:
        hints.append("Currency: not set (set energy.currency to label cost with a currency).")
    if manual_intensity is None and not country_text:
        hints.append(
            "Carbon emissions: not computed (set energy.country or energy.g_co2e_per_kwh)."
        )

    energy_parts = ("measured", "entered") if other_kwh is not None else ("measured",)
    labels = {
        "gpu_energy": "measured" if measured else "not measured",
        "gpu_power": "measured" if measured else "not measured",
        "other_power": "entered" if other_w is not None else None,
        "other_energy": "entered" if other_kwh is not None else None,
        "total_energy": "measured + entered" if total_kwh is not None else None,
        "price_per_kwh": "entered" if price is not None else None,
        "cost": _combine_labels(*energy_parts, "entered") if cost is not None else None,
        "carbon_intensity": intensity_label,
        "emissions": _combine_labels(*energy_parts, intensity_label)
        if co2e_g is not None
        else None,
    }

    if live_price:
        price_label = (
            ("fetched + entered" if adder is not None else "fetched")
            if live_price["days"]
            else "entered fallback"
        )
        if live_price["days"] and live_price["fallback_kwh"]:
            price_label += " + entered fallback"
        # Nothing is labelled that is not there, and energy that was entered stays named.
        labels["price_per_kwh"] = price_label if price is not None else None
        labels["cost"] = (
            _combine_labels(*energy_parts, *price_label.split(" + ")) if cost is not None else None
        )

    statements = {
        "measured": (
            "Only the GPU was measured (via its gpu/power_w sensor). "
            "CPU, memory, disks, cooling and power-supply losses were not measured."
        ),
        "other_watts": (
            f"Rest-of-machine power ({other_w:g} W) was entered by the user, not measured."
            if other_w is not None
            else None
        ),
        "carbon_source": (
            f"Carbon intensity: {CARBON_SOURCE}, {table_entry['year']}, {CARBON_LICENCE}"
            if table_entry is not None
            else None
        ),
        "carbon_caveat": (
            "The carbon intensity factor is a yearly average for the grid, not a marginal figure."
        ),
        "cost_caveat": "A rental or cloud fee is not an electricity cost.",
    }

    if intensity_label == "live":
        statements["carbon_source"] = grid_account["emissions"]["method"]
        statements["carbon_caveat"] = (
            grid_account["emissions"]["basis"]
            + "; "
            + grid_account["emissions"]["scope"]
            + ". Not a marginal figure."
        )
    gpu.pop("_grid_samples", None)
    gpu.pop("_price_samples", None)
    return {
        "gpu": gpu,
        **({"grid": grid_account} if plan else {}),
        "live_price": live_price,
        "other_watts": other_w,
        "other_joules": other_joules,
        "other_kwh": other_kwh,
        "total_joules": total_joules,
        "total_kwh": total_kwh,
        "price_per_kwh": price,
        "currency": currency_text or None,
        "cost": cost,
        "g_co2e_per_kwh": intensity,
        "co2e_g": co2e_g,
        "table": table_entry
        and {
            "source": CARBON_SOURCE,
            "licence": CARBON_LICENCE,
            **table_entry,
        },
        "labels": labels,
        "statements": statements,
        "hints": hints,
    }


def _backend_uses_gpu(backend: dict[str, Any] | None) -> bool | None:
    if not isinstance(backend, dict):
        return None
    name = backend.get("backend")
    if not name:
        return None
    if name == "cpu":
        return False
    caps = backend.get("capabilities")
    if isinstance(caps, dict) and caps.get("fp32") is False:
        return None
    return True


def used_gpu(provenance: dict[str, Any]) -> bool | None:
    """Return whether a run's recorded backend used the GPU, CPU (False), or is unknown."""
    if not isinstance(provenance, dict):
        return None
    history = provenance.get("backend_history") or []
    # A bundle can hold anything here. Read as `compare.current_backend` reads them (that
    # module imports this one): sessions that are not a list count as none, and a session
    # that is not an object as one that registered nothing. A history that is not a list
    # cannot say what the earlier sessions used.
    sessions = provenance.get("backend_sessions")
    sessions = sessions if isinstance(sessions, list) else []
    backends = [s.get("backend") if isinstance(s, dict) else None for s in sessions]
    if history:
        earlier = history if isinstance(history, list) else [None]
        records = backends or [*earlier, provenance.get("backend")]
        verdicts = [_backend_uses_gpu(item) for item in records]
        if verdicts and all(v is False for v in verdicts):
            return False
        if verdicts and all(v is True for v in verdicts):
            return True
        return None
    return _backend_uses_gpu(backends[-1] if backends else provenance.get("backend"))


def coverage(reader: RunReader, gpu: dict[str, Any]) -> tuple[float | None, float | None]:
    """Return `(run_duration_s, coverage_ratio)` for a run and its `gpu_energy` result."""
    status = reader.status()
    started = _number(status.get("started_at"))
    ended = _number(status.get("ended_at"))
    duration_s: float | None = None
    if started is not None and ended is not None:
        diff = ended - started
        if math.isfinite(diff) and diff >= 0.0:
            duration_s = diff

    if not gpu["measured"]:
        return duration_s, None

    covered = float(gpu["seconds_covered"])
    span = covered + float(gpu["seconds_not_covered"])
    stages = gpu.get("stages") or []
    if stages:
        # Energy is counted inside the training stretches only, so the time they lasted is
        # what it covers: a night between two sessions is not time the samples missed.
        trained = sum(max(0.0, float(s["ended_at"]) - float(s["started_at"])) for s in stages)
        denom = max(trained, span)
    else:
        denom = max(duration_s, span) if (duration_s is not None and duration_s > 0.0) else span
    ratio = (covered / denom) if denom > 0.0 else 0.0
    return duration_s, ratio


def configured_energy_settings() -> dict[str, Any]:
    """Return the `[energy]` settings in effect without emitting warnings."""
    from .. import settings

    cfg = settings.load(quiet=True).section("energy")
    return {
        "region": cfg.get("region") or "",
        "live": bool(cfg.get("live")),
        "price_source": cfg.get("price_source") or "",
        "price_adder_per_kwh": cfg.get("price_adder_per_kwh"),
        "other_watts": float(cfg["other_watts"]) if cfg.get("other_watts") is not None else None,
        "price_per_kwh": float(cfg["price_per_kwh"])
        if cfg.get("price_per_kwh") is not None
        else None,
        "currency": (cfg.get("currency") or "").strip() or None,
        "country": (cfg.get("country") or "").strip() or None,
        "g_co2e_per_kwh": float(cfg["g_co2e_per_kwh"])
        if cfg.get("g_co2e_per_kwh") is not None
        else None,
    }


def account_payload(
    gpu: dict[str, Any],
    account: dict[str, Any],
    duration_s: float | None,
    coverage_ratio: float | None,
    gpu_used: bool | None,
) -> dict[str, Any]:
    """Flatten a run's energy account into the unrounded JSON schema."""
    return {
        **({"grid": account["grid"]} if "grid" in account else {}),
        "sensor": gpu.get("sensor", "not recorded"),
        "stages": gpu.get("stages", []),
        "measured": gpu["measured"],
        "status": gpu["status"],
        "reason": gpu["reason"],
        "used_gpu": gpu_used,
        "samples_count": gpu["samples"],
        "first_sample_unix_s": gpu["first_sample_t"],
        "last_sample_unix_s": gpu["last_sample_t"],
        "seconds_covered_s": gpu["seconds_covered"],
        "seconds_not_covered_s": gpu["seconds_not_covered"],
        "run_duration_s": duration_s,
        "coverage_ratio": coverage_ratio,
        "gpu_energy_joules": gpu["joules"],
        "gpu_energy_kwh": gpu["kwh"],
        "gpu_mean_power_w": gpu["mean_watts"],
        "gpu_peak_power_w": gpu["peak_watts"],
        "other_power_w": account["other_watts"],
        "other_energy_joules": account["other_joules"],
        "other_energy_kwh": account["other_kwh"],
        "total_energy_joules": account["total_joules"],
        "total_energy_kwh": account["total_kwh"],
        "live_price": account.get("live_price"),
        "price_per_kwh": account["price_per_kwh"],
        "currency": account["currency"],
        "cost": account["cost"],
        "carbon_intensity_g_co2e_per_kwh": account["g_co2e_per_kwh"],
        "emissions_g_co2e": account["co2e_g"],
        "carbon_table": account["table"],
        "labels": account["labels"],
    }


def run_energy(
    reader: RunReader,
    *,
    other_watts: float | None = None,
    price_per_kwh: float | None = None,
    currency: str | None = None,
    country: str | None = None,
    g_co2e_per_kwh: float | None = None,
    price_source: str = "",
    price_adder_per_kwh: float | None = None,
    region: str | None = None,
    live: bool = False,
    strict_country: bool = True,
) -> dict[str, Any]:
    """Compute a run's unrounded energy account, reading `metrics/system.jsonl` once."""
    gpu = gpu_energy(reader)
    options = dict(
        reader=reader,
        region=region,
        live=live,
        price_source=price_source,
        price_adder_per_kwh=price_adder_per_kwh,
        other_watts=other_watts,
        price_per_kwh=price_per_kwh,
        currency=currency,
        g_co2e_per_kwh=g_co2e_per_kwh,
    )
    try:
        account = energy_account(gpu, country=country, **options)
    except ValueError:
        if strict_country:
            raise
        account = energy_account(gpu, country=None, **options)
    duration_s, coverage_ratio = coverage(reader, gpu)
    gpu_used = used_gpu(reader.provenance())
    return account_payload(gpu, account, duration_s, coverage_ratio, gpu_used)
