"""`tt energy`: GPU energy, electricity cost and carbon for recorded runs."""

from __future__ import annotations

import argparse
import math
from typing import Any

from .. import settings
from ..store.compare import current_backend
from ..store.energy import (
    account_payload,
    coverage,
    energy_account,
    gpu_energy,
    used_gpu,
)
from ..store.reader import RunReader, find_run
from .read_cli import ReadError, Refusal, json_document, lookup_error


def _table(headers: list[str], rows: list[list[str]]) -> str:
    widths = [max(len(h), *(len(r[i]) for r in rows)) for i, h in enumerate(headers)]
    lines = ["  ".join(h.ljust(w) for h, w in zip(headers, widths, strict=True))]
    lines.append("  ".join("-" * w for w in widths))
    lines += ["  ".join(c.ljust(w) for c, w in zip(row, widths, strict=True)) for row in rows]
    return "\n".join(lines)


def fmt_energy(kwh: float | None) -> str:
    if kwh is None:
        return "-"
    if kwh < 0.0001:
        # A run of a few seconds: four decimals of a kWh would print as zero.
        return f"{kwh * 1000:.3g} Wh"
    if kwh < 0.1:
        return f"{kwh:.4f} kWh ({kwh * 1000:.1f} Wh)"
    return f"{kwh:.3f} kWh"


def fmt_cost(cost: float | None, currency: str | None) -> str:
    if cost is None:
        return "-"
    if 0 < abs(cost) < 0.001:
        # A short run costs thousandths of a cent: keep two digits that mean something.
        amount = f"{cost:.{1 - math.floor(math.log10(abs(cost)))}f}"
    else:
        amount = f"{cost:.4f}" if 0 < abs(cost) < 1 else f"{cost:.2f}"
    return f"{amount} {currency}".strip() if currency else amount


def fmt_co2e(co2e_g: float | None) -> str:
    if co2e_g is None:
        return "-"
    if 0 < co2e_g < 0.01:
        # A short run on a clean grid emits thousandths of a gram: keep two digits that mean
        # something instead of printing zero.
        return f"{co2e_g:.{1 - math.floor(math.log10(co2e_g))}f} g"
    return f"{co2e_g:.2f} g" if 0 < co2e_g < 1 else f"{co2e_g:.1f} g"


_fmt_energy = fmt_energy
_fmt_cost = fmt_cost
_fmt_co2e = fmt_co2e


def _resolve_settings(args: argparse.Namespace) -> dict[str, dict[str, Any]]:
    for flag, val in (
        ("--other-watts", args.other_watts),
        ("--price", args.price),
        ("--intensity", args.intensity),
    ):
        if val is not None and (not math.isfinite(val) or val < 0.0):
            raise ReadError(f"tt energy: {flag} must be a finite non-negative number")

    if getattr(args, "region", None) is not None:
        from ..store.regions import find

        try:
            args.region = find(args.region)["code"]
        except ValueError as exc:
            raise ReadError(f"tt energy: {exc}") from None
    effective = settings.load()
    cfg = effective.section("energy")

    def _num(opt: float | None, key: str) -> dict[str, Any]:
        if opt is not None:
            return {"value": float(opt), "source": "option"}
        val = cfg.get(key)
        if val is not None:
            return {"value": float(val), "source": "configuration"}
        return {"value": None, "source": None}

    def _text(opt: str | None, key: str) -> dict[str, Any]:
        if opt is not None:
            cleaned = opt.strip()
            return {"value": cleaned or None, "source": "option" if cleaned else None}
        val = (cfg.get(key) or "").strip()
        if val:
            return {"value": val, "source": "configuration"}
        return {"value": None, "source": None}

    other_watts = _num(args.other_watts, "other_watts")
    price_per_kwh = _num(args.price, "price_per_kwh")
    currency = _text(args.currency, "currency")

    if args.intensity is not None:
        g_co2e_per_kwh = {"value": float(args.intensity), "source": "option"}
        country = _text(args.country, "country")
    elif args.country is not None:
        # An explicit --country flag overrides a configured g_co2e_per_kwh for this call.
        country = _text(args.country, "country")
        g_co2e_per_kwh = {"value": None, "source": None}
    else:
        g_co2e_per_kwh = _num(None, "g_co2e_per_kwh")
        country = _text(None, "country")

    return {
        "region": _text(getattr(args, "region", None), "region"),
        "live": {
            "value": bool(cfg.get("live")) if getattr(args, "live", None) is None else args.live,
            "source": "configuration" if getattr(args, "live", None) is None else "option",
        },
        "price_source": _text("" if args.price is not None else None, "price_source"),
        "price_adder_per_kwh": _num(None, "price_adder_per_kwh"),
        "other_watts": other_watts,
        "price_per_kwh": price_per_kwh,
        "currency": currency,
        "country": country,
        "g_co2e_per_kwh": g_co2e_per_kwh,
    }


def _model_card(reader: RunReader, account: dict[str, Any]) -> dict[str, Any]:
    provenance = reader.provenance()
    hardware = provenance.get("hardware") or {}
    backend = current_backend(provenance)
    gpu_name = backend.get("device_name") or hardware.get("gpu")
    hardware_used = gpu_name or hardware.get("cpu") or None
    table = account["table"]
    emissions = account["co2e_g"]
    if emissions is None:
        source = None
    elif table is not None:
        source = f"{table['source']}, {table['year']}, {table['licence']}"
    else:
        source = "entered by user"
    return {
        "emissions": emissions,
        "source": source,
        "training_type": None,
        "geographical_location": table["area"] if table is not None else None,
        "hardware_used": hardware_used,
    }


def _run_payload(
    reader: RunReader,
    account: dict[str, Any],
    entry: dict[str, Any],
) -> dict[str, Any]:
    return {
        "run_id": reader.id,
        "name": reader.meta().get("name"),
        **entry,
        "statements": account["statements"],
        "hints": account["hints"],
        "model_card": _model_card(reader, account),
    }


def _format_hint(hint: str) -> str:
    """Add an example `tt config set` command to a missing-setting hint."""
    commands = {
        "energy.other_watts": "tt config set energy.other_watts 150",
        "energy.price_per_kwh": "tt config set energy.price_per_kwh 0.30",
        "energy.currency": "tt config set energy.currency USD",
        "energy.country": "tt config set energy.country USA",
    }
    for key, example in commands.items():
        if key in hint:
            return f"{hint} Example: `{example}`"
    return hint


def cmd_energy(args: argparse.Namespace) -> int:
    try:
        readers = [find_run(ref) for ref in args.runs]
    except LookupError as exc:
        typed = lookup_error(exc)
        if typed:
            raise Refusal(
                f"tt energy: {exc}",
                typed.kind,
                typed.code,
                hint=typed.hint,
                candidates=typed.candidates,
            ) from None
        raise Refusal(f"tt energy: {exc}", "error", 1) from None

    resolved = _resolve_settings(args)
    entries: list[tuple[RunReader, dict[str, Any], dict[str, Any]]] = []
    for reader in readers:
        gpu = gpu_energy(reader)
        try:
            account = energy_account(
                gpu,
                reader=reader,
                region=(
                    None
                    if args.country is not None and args.region is None
                    else resolved["region"]["value"]
                ),
                live=resolved["live"]["value"],
                location_override=any(v is not None for v in (args.region, args.country)),
                intensity_override=args.intensity is not None,
                suppress_region_price=args.price is not None,
                price_source=resolved["price_source"]["value"] or "",
                price_adder_per_kwh=resolved["price_adder_per_kwh"]["value"],
                other_watts=resolved["other_watts"]["value"],
                price_per_kwh=resolved["price_per_kwh"]["value"],
                currency=resolved["currency"]["value"],
                country=resolved["country"]["value"],
                g_co2e_per_kwh=resolved["g_co2e_per_kwh"]["value"],
            )
        except ValueError as exc:
            raise ReadError(f"tt energy: {exc}", "error", 1) from None
        duration_s, cov = coverage(reader, gpu)
        entry = account_payload(gpu, account, duration_s, cov, used_gpu(reader.provenance()))
        entries.append((reader, account, entry))

    if args.json:
        payload = {
            "settings": resolved,
            "runs": [_run_payload(reader, account, entry) for reader, account, entry in entries],
        }
        print(json_document(payload))
        return 0

    show_other = resolved["other_watts"]["value"] is not None
    show_cost = any(entry["cost"] is not None for _, _, entry in entries)
    show_carbon = any(a["g_co2e_per_kwh"] is not None for _, a, _ in entries)

    any_measured = any(entry["measured"] for _, _, entry in entries)
    any_unclaimed = any(
        entry["measured"] and entry["used_gpu"] is not True for _, _, entry in entries
    )
    all_unclaimed = any_measured and all(
        entry["used_gpu"] is not True for _, _, entry in entries if entry["measured"]
    )
    gpu_header = "gpu draw while alive (measured)" if all_unclaimed else "gpu (measured)"

    headers = ["run", gpu_header, "covered", "mean GPU"]
    if show_other:
        headers += ["other (entered)", "total"]
    if show_cost:
        headers.append("cost")
    if show_carbon:
        headers.append("co2e")

    rows: list[list[str]] = []
    unmeasured: list[tuple[str, str, int, float | None]] = []
    for reader, account, entry in entries:
        gpu = account["gpu"]
        if entry["measured"]:
            gpu_text = fmt_energy(entry["gpu_energy_kwh"])
            if any_unclaimed and not all_unclaimed:
                if entry["used_gpu"] is False:
                    gpu_text += " (GPU unused)"
                elif entry["used_gpu"] is None:
                    gpu_text += " (GPU unknown)"
            cov = entry["coverage_ratio"]
            row = [
                reader.id,
                gpu_text,
                f"{cov * 100:.1f}%" if cov is not None else "-",
                f"{gpu['mean_watts']:.1f} W",
            ]
        else:
            row = [reader.id, "not measured", "-", "-"]
            unmeasured.append(
                (
                    reader.id,
                    gpu["reason"] or "not measured",
                    gpu["samples"],
                    entry["run_duration_s"],
                )
            )
        if show_other:
            row += [fmt_energy(entry["other_energy_kwh"]), fmt_energy(entry["total_energy_kwh"])]
        if show_cost:
            row.append(fmt_cost(entry["cost"], entry["currency"]))
        if show_carbon:
            row.append(fmt_co2e(entry["emissions_g_co2e"]))
        row[1] += f" (sensor: {entry['sensor']}; GPU only, not wall power)"
        rows.append(row)

    print(_table(headers, rows))
    for reader, _, entry in entries:
        # A run that was never stopped and continued has one stretch, which is the total.
        if len(entry["stages"]) < 2:
            continue
        for index, stage in enumerate(entry["stages"], 1):
            print(
                f"{reader.id} stage {index}: {fmt_energy(stage['kwh'])} "
                f"(sensor: {stage['sensor']}; GPU only, not wall power)"
            )
    print()
    for run_id, reason, samples, duration_s in unmeasured:
        if samples < 2:
            lasted = (
                f"the run lasted {duration_s:.1f} s"
                if duration_s is not None
                else "the run duration was not recorded"
            )
            print(
                f"{run_id}: not measured ({reason}; {lasted}, and the GPU power "
                "sensor is sampled about every 2 seconds, so a run shorter than "
                "that cannot be measured)."
            )
        else:
            print(f"{run_id}: not measured ({reason}).")

    for reader, _, entry in entries:
        if not entry["measured"] or entry["used_gpu"] is True:
            continue
        if entry["used_gpu"] is False:
            fallback_from = current_backend(reader.provenance()).get("fallback_from")
            why = f"fell back from {fallback_from} to cpu" if fallback_from else "backend: cpu"
            print(
                f"{reader.id}: GPU draw while the run was alive; "
                f"the run itself did not use the GPU ({why})."
            )
        else:
            print(
                f"{reader.id}: GPU draw while the run was alive; "
                "the tool cannot tell whether the run used the GPU (backend not verified)."
            )

    from ..store.grid import describe_runs as describe_grids

    for line in describe_grids(
        [(reader.id, account.get("grid")) for reader, account, _ in entries]
    ):
        print(line)

    from ..store.prices import describe_runs

    for line in describe_runs(
        [(reader.id, account.get("live_price")) for reader, account, _ in entries]
    ):
        print(line)

    sample_account = entries[0][1]
    statements = sample_account["statements"]
    any_other = any(entry["other_energy_kwh"] is not None for _, _, entry in entries)
    any_cost = any(entry["cost"] is not None for _, _, entry in entries)
    any_carbon = any(entry["emissions_g_co2e"] is not None for _, _, entry in entries)
    any_carbon_table = any(
        entry["emissions_g_co2e"] is not None and entry["carbon_table"] is not None
        for _, _, entry in entries
    )

    if any_measured:
        print(f"Measured: {statements['measured']}")
        entered_bits: list[str] = []
        if any_other:
            entered_bits.append(f"rest-of-machine power ({resolved['other_watts']['value']:g} W)")
        if (
            any_cost
            and resolved["price_per_kwh"]["value"] is not None
            and any(not account.get("live_price") for _, account, _ in entries)
        ):
            curr = f" {resolved['currency']['value']}" if resolved["currency"]["value"] else ""
            entered_bits.append(
                f"electricity price ({resolved['price_per_kwh']['value']:g}{curr}/kWh)"
            )
        if any_carbon and sample_account["labels"]["carbon_intensity"] == "entered":
            entered_bits.append(
                f"carbon intensity ({sample_account['g_co2e_per_kwh']:g} g CO2e/kWh)"
            )
        if entered_bits:
            print(f"Entered by user (not measured): {'; '.join(entered_bits)}.")

    if any_carbon_table and statements["carbon_source"]:
        print(statements["carbon_source"])
    if any_carbon and statements["carbon_caveat"]:
        print(statements["carbon_caveat"])
    if any_cost:
        print(statements["cost_caveat"])
    for hint in sample_account["hints"]:
        print(f"Hint: {_format_hint(hint)}")
    return 0


def register(sub: Any) -> None:
    p = sub.add_parser(
        "energy",
        help="GPU energy, electricity cost and carbon for recorded runs",
        description=(
            "Integrate recorded GPU power (gpu/power_w) over time for one or more runs, "
            "optionally adding an entered rest-of-machine power figure, electricity tariff "
            "and grid carbon intensity."
        ),
        epilog=(
            "examples:\n"
            "  tt energy latest\n"
            "  tt energy latest --other-watts 120 --price 0.25 --currency GBP --country GBR"
        ),
    )
    p.add_argument("runs", nargs="+", metavar="RUN", help="run id, unique part of one, or name")
    p.add_argument(
        "--other-watts",
        type=float,
        metavar="WATTS",
        help="constant power for the rest of the machine, in watts",
    )
    p.add_argument(
        "--price",
        type=float,
        metavar="AMOUNT",
        help="electricity price per kWh",
    )
    p.add_argument(
        "--currency",
        metavar="CODE",
        help="currency label for the electricity cost (such as GBP, EUR, USD)",
    )
    p.add_argument(
        "--live",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="use the live generation mix for this call",
    )
    p.add_argument("--region", metavar="CODE", help="region code for this call, such as GBR/13")
    p.add_argument(
        "--country",
        metavar="COUNTRY",
        help="ISO 3166 alpha-3 country code or exact English area name from the carbon table",
    )
    p.add_argument(
        "--intensity",
        type=float,
        metavar="G_CO2E_PER_KWH",
        help="grid carbon intensity in g CO2e/kWh (overrides --country and energy.country)",
    )
    p.add_argument("--json", action="store_true", help="print strict JSON with unrounded numbers")
    p.set_defaults(func=cmd_energy)
