"""GPU energy, electricity cost and carbon accounting tests."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import pytest

from training_tracker import settings
from training_tracker.launcher.cli import main
from training_tracker.store import RunPaths, RunReader
from training_tracker.store.energy import (
    carbon_table,
    energy_account,
    gpu_energy,
    lookup_country,
    run_energy,
    used_gpu,
)


@pytest.fixture
def isolated(store: Path, monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Path:
    """Point TT_HOME and TT_CONFIG_DIR at temporary directories."""
    config_dir = tmp_path / "config"
    monkeypatch.setenv("TT_HOME", str(store))
    monkeypatch.setenv("TT_CONFIG_DIR", str(config_dir))
    monkeypatch.setenv("TT_PROJECT_DIR", "")
    settings._forget()
    settings._TRACKED.clear()
    settings._EMITTED.clear()
    return store


def _write_run(
    home: Path,
    run_id: str,
    samples: list[dict[str, Any]] | None = None,
    *,
    name: str | None = None,
    started_at: float | None = None,
    ended_at: float | None = None,
    gpu_name: str | None = None,
    trailing_partial: bytes = b"",
) -> RunReader:
    root = home / "runs" / run_id
    paths = RunPaths(root)
    paths.ensure()
    paths.run_json.write_text(
        json.dumps(
            {
                "schema_version": 1,
                "id": run_id,
                "name": name or run_id,
                "project": "energy-test",
                "created": 1_700_000_000.0,
            }
        ),
        encoding="utf-8",
    )
    status: dict[str, Any] = {"state": "finished"}
    if started_at is not None:
        status["started_at"] = started_at
    if ended_at is not None:
        status["ended_at"] = ended_at
    paths.status_json.write_text(json.dumps(status), encoding="utf-8")
    if gpu_name is not None:
        paths.provenance_json.write_text(
            json.dumps({"hardware": {"gpu": gpu_name}}),
            encoding="utf-8",
        )
    if samples is not None:
        raw = b"".join((json.dumps(sample) + "\n").encode("utf-8") for sample in samples)
        paths.system.write_bytes(raw + trailing_partial)
    return RunReader(root)


def test_constant_power_over_one_hour_gives_tenth_kwh(isolated: Path) -> None:
    samples = [{"t": float(t), "m": {"gpu/power_w": 100.0}} for t in range(0, 3601, 2)]
    reader = _write_run(isolated, "20261117-100000-aaaa", samples)
    result = gpu_energy(reader)
    assert result["measured"] is True
    assert result["status"] == "measured"
    assert result["joules"] == pytest.approx(360_000.0, abs=1e-6)
    assert result["kwh"] == pytest.approx(0.1, abs=1e-9)
    assert result["samples"] == 1801
    assert result["seconds_covered"] == pytest.approx(3600.0)
    assert result["seconds_not_covered"] == pytest.approx(0.0)
    assert result["mean_watts"] == pytest.approx(100.0)
    assert result["peak_watts"] == pytest.approx(100.0)
    assert result["first_sample_t"] == 0.0
    assert result["last_sample_t"] == 3600.0


def test_ramp_is_integrated_with_trapezoid_rule(isolated: Path) -> None:
    # Linear ramp from 50 W to 150 W over 0..10 s -> average 100 W -> 1000 J.
    samples = [
        {"t": 0.0, "m": {"gpu/power_w": 50.0}},
        {"t": 2.0, "m": {"gpu/power_w": 70.0}},
        {"t": 6.0, "m": {"gpu/power_w": 110.0}},
        {"t": 10.0, "m": {"gpu/power_w": 150.0}},
    ]
    reader = _write_run(isolated, "20261117-100001-bbbb", samples)
    result = gpu_energy(reader)
    assert result["joules"] == pytest.approx(1000.0)
    assert result["kwh"] == pytest.approx(1000.0 / 3_600_000.0)
    assert result["mean_watts"] == pytest.approx(100.0)
    assert result["peak_watts"] == pytest.approx(150.0)


def test_one_long_gap_among_three_samples_is_still_a_gap(isolated: Path) -> None:
    samples = [
        {"t": 0.0, "m": {"gpu/power_w": 200.0}},
        {"t": 2.0, "m": {"gpu/power_w": 200.0}},
        {"t": 3602.0, "m": {"gpu/power_w": 200.0}},
    ]
    reader = _write_run(isolated, "20261117-100009-dddd", samples)
    result = gpu_energy(reader)
    assert result["seconds_covered"] == pytest.approx(2.0)
    assert result["seconds_not_covered"] == pytest.approx(3600.0)
    assert result["joules"] == pytest.approx(400.0)


def test_gap_is_not_integrated_across_and_is_reported(isolated: Path) -> None:
    # Median interval is 2 s, so gap limit is 10 s. The 100 s jump is a gap.
    samples = [
        {"t": 0.0, "m": {"gpu/power_w": 100.0}},
        {"t": 2.0, "m": {"gpu/power_w": 100.0}},
        {"t": 4.0, "m": {"gpu/power_w": 100.0}},
        {"t": 104.0, "m": {"gpu/power_w": 200.0}},
        {"t": 106.0, "m": {"gpu/power_w": 200.0}},
    ]
    reader = _write_run(isolated, "20261117-100002-cccc", samples)
    result = gpu_energy(reader)
    assert result["seconds_covered"] == pytest.approx(6.0)
    assert result["seconds_not_covered"] == pytest.approx(100.0)
    # 4 s at 100 W (400 J) + 2 s at 200 W (400 J) = 800 J; gap is skipped.
    assert result["joules"] == pytest.approx(800.0)


def test_zero_or_one_sample_returns_not_measured_and_never_zero(isolated: Path) -> None:
    no_file = _write_run(isolated, "20261117-100003-dddd", None)
    no_power = _write_run(
        isolated,
        "20261117-100004-eeee",
        [{"t": 1.0, "m": {"cpu/util": 10.0}}, {"t": 3.0, "m": {"cpu/util": 12.0}}],
    )
    one_sample = _write_run(
        isolated,
        "20261117-100005-ffff",
        [{"t": 1.0, "m": {"gpu/power_w": 80.0}}],
    )
    for reader, expected_count in ((no_file, 0), (no_power, 0), (one_sample, 1)):
        result = gpu_energy(reader)
        assert result["measured"] is False
        assert result["status"] == "not measured"
        assert isinstance(result["reason"], str) and result["reason"]
        assert result["samples"] == expected_count
        for key in (
            "joules",
            "kwh",
            "seconds_covered",
            "seconds_not_covered",
            "mean_watts",
            "peak_watts",
            "first_sample_t",
            "last_sample_t",
        ):
            assert result[key] is None


def test_cutoff_last_line_is_tolerated(isolated: Path) -> None:
    samples = [
        {"t": 0.0, "m": {"gpu/power_w": 120.0}},
        {"t": 2.0, "m": {"gpu/power_w": 120.0}},
    ]
    reader = _write_run(
        isolated,
        "20261117-100006-gggg",
        samples,
        trailing_partial=b'{"t": 4.0, "m": {"gpu/power_w": 99',
    )
    result = gpu_energy(reader)
    assert result["measured"] is True
    assert result["samples"] == 2
    assert result["joules"] == pytest.approx(240.0)


def test_cost_and_carbon_from_settings_and_hand_intensity_wins(
    isolated: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    samples = [{"t": float(t), "m": {"gpu/power_w": 100.0}} for t in range(0, 3601, 2)]
    reader = _write_run(
        isolated,
        "20261117-100007-hhhh",
        samples,
        started_at=0.0,
        ended_at=3600.0,
        gpu_name="Test GPU 8GB",
    )
    cfg_path = settings.global_config_path()
    cfg_path.parent.mkdir(parents=True, exist_ok=True)
    cfg_path.write_text(
        '[energy]\nother_watts = 200\nprice_per_kwh = 0.25\ncurrency = "GBP"\ncountry = "GBR"\n',
        encoding="utf-8",
    )
    settings._forget()

    assert main(["energy", reader.id]) == 0
    out = capsys.readouterr().out
    assert "0.100 kWh" in out
    assert "0.200 kWh" in out
    assert "0.300 kWh" in out
    assert "0.0750 GBP" in out
    gbr = lookup_country("GBR")
    expected_co2 = 0.3 * gbr["g_co2e_per_kwh"]
    assert f"{expected_co2:.1f} g" in out
    assert f"Carbon intensity: Ember, Yearly Electricity Data, {gbr['year']}, CC BY 4.0" in out
    assert "average" in out and "marginal" in out
    assert "rental or cloud fee is not an electricity cost" in out

    # The entered total wins; the separate generation mix still needs attribution.
    cfg_path.write_text(
        "[energy]\n"
        "other_watts = 200\n"
        "price_per_kwh = 0.25\n"
        'currency = "GBP"\n'
        'country = "GBR"\n'
        "g_co2e_per_kwh = 500\n",
        encoding="utf-8",
    )
    settings._forget()
    assert main(["energy", reader.id]) == 0
    manual_out = capsys.readouterr().out
    assert "150.0 g" in manual_out
    assert "Carbon intensity: Ember" not in manual_out
    assert "Ember, Yearly Electricity Data" in manual_out
    assert "CC BY 4.0" in manual_out
    assert "total intensity entered by the user; not the sum of the sources" in manual_out


def test_country_matching_and_unknown_country_suggestions() -> None:
    upper = lookup_country("GBR")
    lower = lookup_country("gbr")
    mixed = lookup_country("gBr")
    by_name = lookup_country("United Kingdom")
    assert upper == lower == mixed == by_name
    assert upper["iso3"] == "GBR"

    with pytest.raises(ValueError) as exc_info:
        lookup_country("Germny")
    message = str(exc_info.value)
    assert "Germany (DEU)" in message
    assert len(message.split("close matches:", 1)[1].split(",")) >= 2

    with pytest.raises(ValueError) as code_exc:
        lookup_country("GBX")
    assert "United Kingdom (GBR)" in str(code_exc.value)


def test_absent_settings_produce_hints_without_error(isolated: Path) -> None:
    # 2 s steps for 1800 s at 100 W gives 0.05 kWh without gaps.
    samples = [{"t": float(t), "m": {"gpu/power_w": 100.0}} for t in range(0, 1801, 2)]
    reader = _write_run(isolated, "20261117-100008-iiii", samples)
    account = energy_account(gpu_energy(reader))
    assert account["cost"] is None and account["co2e_g"] is None
    joined = "\n".join(account["hints"])
    assert "energy.other_watts" in joined
    assert "energy.price_per_kwh" in joined
    assert "energy.country" in joined and "energy.g_co2e_per_kwh" in joined


def test_json_output_is_strict_with_units_labels_and_model_card(
    isolated: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    samples = [{"t": float(t), "m": {"gpu/power_w": 50.0}} for t in range(0, 1801, 2)]
    measured = _write_run(
        isolated,
        "20261117-100009-jjjj",
        samples,
        started_at=0.0,
        ended_at=1800.0,
        gpu_name="Radeon Test",
    )
    unmeasured = _write_run(isolated, "20261117-100010-kkkk", [])

    cfg_path = settings.global_config_path()
    cfg_path.parent.mkdir(parents=True, exist_ok=True)
    cfg_path.write_text('[energy]\ncountry = "FRA"\nother_watts = 50\n', encoding="utf-8")
    settings._forget()

    assert (
        main(
            [
                "energy",
                measured.id,
                unmeasured.id,
                "--price",
                "0.3",
                "--currency",
                "EUR",
                "--json",
            ]
        )
        == 0
    )
    raw = capsys.readouterr().out

    def _reject_constant(val: str) -> None:
        raise ValueError(f"non-standard JSON constant {val!r}")

    payload = json.loads(raw, parse_constant=_reject_constant)
    assert payload["settings"]["other_watts"] == {"value": 50.0, "source": "configuration"}
    assert payload["settings"]["price_per_kwh"] == {"value": 0.3, "source": "option"}
    assert payload["settings"]["currency"] == {"value": "EUR", "source": "option"}
    assert payload["settings"]["country"] == {"value": "FRA", "source": "configuration"}

    first, second = payload["runs"]
    assert first["gpu_energy_kwh"] == pytest.approx(0.025, abs=1e-12)
    assert first["gpu_energy_joules"] == pytest.approx(90_000.0, abs=1e-6)
    assert first["other_energy_kwh"] == pytest.approx(0.025, abs=1e-12)
    assert first["total_energy_kwh"] == pytest.approx(0.05, abs=1e-12)
    assert first["labels"]["gpu_energy"] == "measured"
    assert first["labels"]["other_energy"] == "entered"
    assert first["labels"]["carbon_intensity"] == "table"

    fra = lookup_country("FRA")
    card = first["model_card"]
    assert set(card) == {
        "emissions",
        "source",
        "training_type",
        "geographical_location",
        "hardware_used",
    }
    assert card["emissions"] == pytest.approx(0.05 * fra["g_co2e_per_kwh"])
    assert "Ember, Yearly Electricity Data" in card["source"]
    assert card["training_type"] is None
    assert card["geographical_location"] == "France"
    assert card["hardware_used"] == "Radeon Test"

    assert second["measured"] is False
    assert second["gpu_energy_kwh"] is None
    assert second["model_card"]["emissions"] is None
    assert second["model_card"]["hardware_used"] is None


def test_text_shows_wh_below_tenth_kwh_and_missing_run_errors(
    isolated: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    samples = [{"t": float(t), "m": {"gpu/power_w": 50.0}} for t in range(0, 1801, 2)]
    reader = _write_run(isolated, "20261117-100011-mmmm", samples)
    assert main(["energy", reader.id]) == 0
    out = capsys.readouterr().out
    assert "0.0250 kWh (25.0 Wh)" in out

    assert main(["energy", "no-such-run"]) == 3
    assert "no run matches" in capsys.readouterr().err
    assert main(["energy", reader.id, "--country", "Germny"]) == 1
    assert "close matches" in capsys.readouterr().err


def test_cli_overrides_apply_only_to_that_call(
    isolated: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    samples = [{"t": float(t), "m": {"gpu/power_w": 100.0}} for t in range(0, 3601, 2)]
    reader = _write_run(isolated, "20261117-100012-nnnn", samples)
    cfg_path = settings.global_config_path()
    cfg_path.parent.mkdir(parents=True, exist_ok=True)
    cfg_path.write_text("[energy]\ng_co2e_per_kwh = 500\n", encoding="utf-8")
    settings._forget()

    assert main(["energy", reader.id, "--country", "FRA", "--other-watts", "100", "--json"]) == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["settings"]["country"] == {"value": "FRA", "source": "option"}
    assert payload["settings"]["other_watts"] == {"value": 100.0, "source": "option"}
    fra = lookup_country("FRA")
    assert payload["runs"][0]["emissions_g_co2e"] == pytest.approx(0.2 * fra["g_co2e_per_kwh"])

    # Configured g_co2e_per_kwh still stands on the next call.
    assert main(["energy", reader.id, "--json"]) == 0
    next_payload = json.loads(capsys.readouterr().out)
    assert next_payload["settings"]["g_co2e_per_kwh"] == {
        "value": 500.0,
        "source": "configuration",
    }
    assert next_payload["runs"][0]["emissions_g_co2e"] == pytest.approx(50.0)


def test_carbon_table_loads_with_world_and_positive_values() -> None:
    rows = carbon_table()
    assert len(rows) > 100
    wld = [row for row in rows if row["iso3"] == "WLD"]
    assert len(wld) == 1
    assert wld[0]["area"] == "World"
    for row in rows:
        assert row["iso3"] and row["area"]
        assert row["year"] >= 2000
        assert math.isfinite(row["g_co2e_per_kwh"]) and row["g_co2e_per_kwh"] > 0.0


def test_bad_energy_settings_warn_and_are_ignored(
    isolated: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cfg_path = settings.global_config_path()
    cfg_path.parent.mkdir(parents=True, exist_ok=True)
    cfg_path.write_text(
        "[energy]\n"
        "other_watts = -5\n"
        'price_per_kwh = "free"\n'
        "currency = 42\n"
        "country = 99\n"
        "g_co2e_per_kwh = -1\n",
        encoding="utf-8",
    )
    loaded = settings.load(refresh=True, quiet=True)
    assert loaded.get("energy") == {
        "region": "",
        "live": False,
        "use": "personal",
        "mirror": "https://raw.githubusercontent.com/waramos/reapoch-energy-data/main",
        "price_source": "",
        "price_adder_per_kwh": None,
        "other_watts": None,
        "price_per_kwh": None,
        "currency": "",
        "country": "",
        "g_co2e_per_kwh": None,
    }
    assert len(loaded.warnings) == 5

    # Machine settings in a committed tt.toml must be ignored too.
    project = tmp_path / "proj"
    project.mkdir()
    (project / "tt.toml").write_text("[energy]\nother_watts = 100\n", encoding="utf-8")
    monkeypatch.setenv("TT_PROJECT_DIR", str(project))
    loaded_project = settings.load(refresh=True, quiet=True)
    assert loaded_project.get("energy.other_watts") is None
    assert any("energy.other_watts" in w and "tt.local.toml" in w for w in loaded_project.warnings)


def test_short_run_explains_sampling_interval_and_hints_show_config_set(
    isolated: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    reader = _write_run(
        isolated,
        "20261117-100013-short",
        [{"t": 10.5, "m": {"gpu/power_w": 45.0}}],
        started_at=10.0,
        ended_at=11.2,
    )
    assert main(["energy", reader.id]) == 0
    out = capsys.readouterr().out
    assert "1.2 s" in out
    assert "every 2 seconds" in out
    assert "tt config set energy.other_watts" in out
    assert "tt config set energy.price_per_kwh" in out
    assert "tt config set energy.country" in out


def _strict_json(raw: str) -> Any:
    def _reject(token: str) -> None:
        raise ValueError(f"non-standard JSON constant {token!r}")

    return json.loads(raw, parse_constant=_reject)


def _write_rich_run(
    home: Path,
    run_id: str,
    samples: list[dict[str, Any]] | None,
    *,
    name: str | None = None,
    backend: dict[str, Any] | None = None,
    scalars: dict[str, list[float]] | None = None,
    primary: str | None = None,
    direction: str = "max",
    started_at: float = 0.0,
    ended_at: float = 1800.0,
) -> RunReader:
    reader = _write_run(
        home,
        run_id,
        samples,
        name=name,
        started_at=started_at,
        ended_at=ended_at,
    )
    if backend is not None:
        reader.paths.provenance_json.write_text(
            json.dumps({"backend": backend, "hardware": {"gpu": "Test GPU"}}),
            encoding="utf-8",
        )
    if primary is not None:
        reader.paths.declarations_json.write_text(
            json.dumps(
                {
                    "schema": 1,
                    "task": "test",
                    "primary": primary,
                    "metrics": {primary: {"direction": direction, "split": "val"}},
                }
            ),
            encoding="utf-8",
        )
    if scalars:
        lines: list[str] = []
        count = max(len(vals) for vals in scalars.values())
        for step in range(count):
            row = {k: vals[step] for k, vals in scalars.items() if step < len(vals)}
            lines.append(json.dumps({"step": step, "t": float(step), "m": row}))
        reader.paths.scalars.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return reader


def _gpu_backend(name: str = "rocm") -> dict[str, Any]:
    return {
        "backend": name,
        "device": "cuda:0",
        "device_name": "Test GPU",
        "capabilities": {"fp32": True, "device_checked": "cuda:0"},
    }


def test_show_energy_measured_with_and_without_settings_and_unmeasured(
    isolated: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    samples = [{"t": float(t), "m": {"gpu/power_w": 50.0}} for t in range(0, 1801, 2)]
    measured = _write_rich_run(
        isolated,
        "20261117-100020-showm",
        samples,
        backend=_gpu_backend(),
    )
    unmeasured = _write_rich_run(isolated, "20261117-100021-showu", None)

    assert main(["show", unmeasured.id]) == 0
    unm_out = capsys.readouterr().out
    assert "energy: not measured (no gpu/power_w samples)" in unm_out

    assert main(["show", unmeasured.id, "--json"]) == 0
    unm_json = _strict_json(capsys.readouterr().out)
    assert unm_json["energy"]["measured"] is False
    assert unm_json["energy"]["gpu_energy_kwh"] is None

    assert main(["show", measured.id]) == 0
    plain_out = capsys.readouterr().out
    assert "\nenergy\n" in plain_out
    assert "0.0250 kWh (25.0 Wh)" in plain_out
    assert "100.0% of run covered" in plain_out
    assert "measured" in plain_out
    assert "other" not in plain_out and "cost" not in plain_out

    cfg_path = settings.global_config_path()
    cfg_path.parent.mkdir(parents=True, exist_ok=True)
    cfg_path.write_text(
        '[energy]\nother_watts = 150\nprice_per_kwh = 0.25\ncurrency = "GBP"\ncountry = "GBR"\n',
        encoding="utf-8",
    )
    settings._forget()

    assert main(["show", measured.id]) == 0
    full_out = capsys.readouterr().out
    assert "0.0250 kWh (25.0 Wh)" in full_out
    assert "0.0750 kWh (75.0 Wh)" in full_out
    assert "0.100 kWh" in full_out
    assert "0.0250 GBP" in full_out
    assert "entered" in full_out
    assert "measured + entered" in full_out
    assert "table" in full_out
    assert "CO2e" in full_out

    assert main(["show", measured.id, "--json"]) == 0
    full_json = _strict_json(capsys.readouterr().out)
    energy = full_json["energy"]
    assert energy["measured"] is True
    assert energy["used_gpu"] is True
    assert energy["coverage_ratio"] == pytest.approx(1.0)
    assert energy["gpu_energy_kwh"] == pytest.approx(0.025, abs=1e-12)
    assert energy["other_energy_kwh"] == pytest.approx(0.075, abs=1e-12)
    assert energy["total_energy_kwh"] == pytest.approx(0.1, abs=1e-12)
    assert energy["cost"] == pytest.approx(0.025, abs=1e-12)
    gbr = lookup_country("GBR")
    assert energy["emissions_g_co2e"] == pytest.approx(0.1 * gbr["g_co2e_per_kwh"])
    assert "summary" in full_json and "storage" in full_json


def test_compare_energy_measured_mixed_and_per_improvement(
    isolated: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    s1 = [{"t": float(t), "m": {"gpu/power_w": 40.0}} for t in range(0, 1801, 2)]  # 20 Wh
    s2 = [{"t": float(t), "m": {"gpu/power_w": 60.0}} for t in range(0, 1801, 2)]  # 30 Wh
    r1 = _write_rich_run(
        isolated,
        "20261117-100030-cmpa",
        s1,
        backend=_gpu_backend(),
        primary="val/dice",
        direction="max",
        scalars={"val/dice": [0.70, 0.75, 0.80]},
    )
    r2 = _write_rich_run(
        isolated,
        "20261117-100031-cmpb",
        s2,
        backend=_gpu_backend(),
        primary="val/dice",
        direction="max",
        scalars={"val/dice": [0.70, 0.90, 0.85]},
    )
    unmeasured = _write_rich_run(
        isolated,
        "20261117-100032-cmpu",
        None,
        backend=_gpu_backend(),
        primary="val/dice",
        direction="max",
        scalars={"val/dice": [0.70, 0.80]},
    )

    cfg_path = settings.global_config_path()
    cfg_path.parent.mkdir(parents=True, exist_ok=True)
    cfg_path.write_text(
        '[energy]\nother_watts = 100\nprice_per_kwh = 0.20\ncurrency = "EUR"\n',
        encoding="utf-8",
    )
    settings._forget()

    assert main(["compare", r1.id, r2.id]) == 0
    out = capsys.readouterr().out
    assert "gpu energy" in out
    assert "total energy" in out
    assert "cost" in out
    # r1 improved by 0.10 (200 Wh/unit -> 2.0 Wh per 0.01 val/dice); r2 improved by 0.20 (1.5).
    assert "Wh per 0.01 val/dice" in out
    assert "not shown" not in out

    assert main(["compare", r1.id, r2.id, "--json"]) == 0
    payload = _strict_json(capsys.readouterr().out)
    assert len(payload["energy"]) == 2
    assert payload["energy"][0]["gpu_energy_kwh"] == pytest.approx(0.02, abs=1e-12)
    assert payload["energy"][1]["gpu_energy_kwh"] == pytest.approx(0.03, abs=1e-12)
    epi = payload["energy_per_improvement"]
    assert epi["metric"] == "val/dice"
    assert epi["direction"] == "max"
    assert epi["improvement"] == [pytest.approx(0.1), pytest.approx(0.2)]
    assert epi["gpu_kwh_per_unit"] == [pytest.approx(0.2), pytest.approx(0.15)]

    # Mixed measured and unmeasured adds a caution in both text and JSON.
    assert main(["compare", r1.id, unmeasured.id]) == 0
    mixed_out = capsys.readouterr().out
    assert "cannot be compared" in mixed_out
    assert "not measured" in mixed_out
    assert main(["compare", r1.id, unmeasured.id, "--json"]) == 0
    mixed_json = _strict_json(capsys.readouterr().out)
    assert any(
        c["section"] == "energy" and c["kind"] == "unmeasured_energy"
        for c in mixed_json["cautions"]
    )


def test_compare_energy_per_improvement_missing_or_mismatched_primary(
    isolated: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    samples = [{"t": float(t), "m": {"gpu/power_w": 50.0}} for t in range(0, 1801, 2)]
    dice_max = _write_rich_run(
        isolated,
        "20261117-100040-dmax",
        samples,
        backend=_gpu_backend(),
        primary="val/dice",
        direction="max",
        scalars={"val/dice": [0.5, 0.8]},
    )
    dice_min = _write_rich_run(
        isolated,
        "20261117-100041-dmin",
        samples,
        backend=_gpu_backend(),
        primary="val/dice",
        direction="min",
        scalars={"val/dice": [0.8, 0.5]},
    )
    loss_min = _write_rich_run(
        isolated,
        "20261117-100042-lmin",
        samples,
        backend=_gpu_backend(),
        primary="val/loss",
        direction="min",
        scalars={"val/loss": [1.0, 0.4]},
    )
    plain = _write_rich_run(
        isolated,
        "20261117-100043-none",
        samples,
        backend=_gpu_backend(),
        scalars={"loss": [1.0, 0.4]},
    )

    for left, right, expected_why in (
        (dice_max, plain, "not all runs declare a primary metric"),
        (plain, plain, "no run declares a primary metric"),
        (dice_max, loss_min, "different primary metrics"),
        (dice_max, dice_min, "different directions"),
    ):
        if left is right:
            plain2 = _write_rich_run(
                isolated,
                "20261117-100044-non2",
                samples,
                backend=_gpu_backend(),
                scalars={"loss": [1.0, 0.4]},
            )
            assert main(["compare", plain.id, plain2.id]) == 0
            out = capsys.readouterr().out
            assert "energy per unit of improvement:" in out
            assert expected_why in out
            assert "Wh per " not in out
            continue
        assert main(["compare", left.id, right.id]) == 0
        out = capsys.readouterr().out
        assert "energy per unit of improvement:" in out
        assert expected_why in out
        assert "Wh per " not in out


def test_ls_never_reads_system_and_show_compare_read_once_per_run(
    isolated: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    samples = [{"t": float(t), "m": {"gpu/power_w": 50.0}} for t in range(0, 1801, 2)]
    r1 = _write_rich_run(isolated, "20261117-100050-perf1", samples, backend=_gpu_backend())
    r2 = _write_rich_run(isolated, "20261117-100051-perf2", samples, backend=_gpu_backend())

    calls = 0
    orig_system = RunReader.system

    def counted_system(self: RunReader) -> list[dict[str, Any]]:
        nonlocal calls
        calls += 1
        return orig_system(self)

    monkeypatch.setattr(RunReader, "system", counted_system)

    assert main(["ls"]) == 0
    capsys.readouterr()
    assert calls == 0

    assert main(["show", r1.id]) == 0
    capsys.readouterr()
    assert calls == 1

    calls = 0
    assert main(["compare", r1.id, r2.id]) == 0
    capsys.readouterr()
    assert calls == 2


def test_cpu_fallback_and_unverified_gpu_labels_across_commands(
    isolated: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    samples = [{"t": float(t), "m": {"gpu/power_w": 12.0}} for t in range(0, 1801, 2)]
    cpu_run = _write_rich_run(
        isolated,
        "20261117-100060-cpu0",
        samples,
        backend={"backend": "cpu"},
    )
    fallback_run = _write_rich_run(
        isolated,
        "20261117-100061-fb00",
        samples,
        backend={"backend": "cpu", "fallback_from": "rocm"},
    )
    unverified_run = _write_rich_run(isolated, "20261117-100062-unv0", samples, backend=None)
    gpu_run = _write_rich_run(
        isolated,
        "20261117-100063-gpu0",
        samples,
        backend=_gpu_backend(),
    )

    cmd = ["energy", cpu_run.id, fallback_run.id, unverified_run.id, gpu_run.id, "--json"]
    assert main(cmd) == 0
    energy_json = _strict_json(capsys.readouterr().out)
    assert [r["used_gpu"] for r in energy_json["runs"]] == [False, False, None, True]

    for reader, phrase in (
        (cpu_run, "did not use the GPU"),
        (fallback_run, "did not use the GPU"),
        (unverified_run, "cannot tell"),
    ):
        assert main(["energy", reader.id]) == 0
        e_out = capsys.readouterr().out
        assert "while the run was alive" in e_out
        assert phrase in e_out

        assert main(["show", reader.id]) == 0
        s_out = capsys.readouterr().out
        assert "while the run was alive" in s_out
        assert phrase in s_out

    assert main(["show", cpu_run.id, "--json"]) == 0
    assert _strict_json(capsys.readouterr().out)["energy"]["used_gpu"] is False
    assert main(["show", unverified_run.id, "--json"]) == 0
    assert _strict_json(capsys.readouterr().out)["energy"]["used_gpu"] is None

    assert main(["compare", cpu_run.id, gpu_run.id]) == 0
    cmp_out = capsys.readouterr().out
    assert "while the run was alive" in cmp_out
    assert "did not use the GPU" in cmp_out
    assert main(["compare", cpu_run.id, gpu_run.id, "--json"]) == 0
    cmp_json = _strict_json(capsys.readouterr().out)
    assert [e["used_gpu"] for e in cmp_json["energy"]] == [False, True]


@pytest.mark.parametrize(
    ("provenance", "expected"),
    [
        ({"backend_sessions": [{"session": 0, "backend": _gpu_backend()}]}, True),
        ({"backend_sessions": {"x": {}}, "backend": {"backend": "cpu"}}, False),
        ({"backend_sessions": [1]}, None),
        ({"backend_sessions": [{"backend": {"backend": "cpu"}}, 1]}, None),
        (
            {
                "backend_history": [{"backend": "cpu"}],
                "backend_sessions": {"x": {}},
                "backend": {"backend": "cpu"},
            },
            False,
        ),
        (
            {
                "backend_history": [{"backend": "cpu"}],
                "backend_sessions": [1, {"backend": {"backend": "cpu"}}],
            },
            None,
        ),
        ({"backend_history": 5, "backend": {"backend": "cpu"}}, None),
    ],
)
def test_used_gpu_reads_sessions_of_the_wrong_shape_as_compare_does(provenance, expected) -> None:
    """Sessions that are not a list count as none, and one that is not an object as one that
    registered nothing; a history that is not a list cannot say what the run used."""
    assert used_gpu(provenance) is expected


def test_a_lenient_account_leaves_out_a_country_it_does_not_know(isolated: Path) -> None:
    """`tt show` and `tt compare` ask for one, and still get an account with no country."""
    samples = [{"t": float(t), "m": {"gpu/power_w": 50.0}} for t in range(0, 61, 2)]
    reader = _write_run(isolated, "20261117-100090-cty0", samples)
    with pytest.raises(ValueError):
        run_energy(reader, country="Atlantis", other_watts=10.0)
    lenient = run_energy(reader, country="Atlantis", other_watts=10.0, strict_country=False)
    assert lenient == run_energy(reader, other_watts=10.0)
    assert lenient["other_power_w"] == 10.0


def test_energy_statements_print_only_when_applicable(
    isolated: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    unmeasured = _write_run(isolated, "20261117-100070-unm", None, started_at=0.0, ended_at=10.0)
    cfg_path = settings.global_config_path()
    cfg_path.parent.mkdir(parents=True, exist_ok=True)
    cfg_path.write_text(
        '[energy]\nother_watts = 100\nprice_per_kwh = 0.25\ncurrency = "GBP"\ncountry = "GBR"\n',
        encoding="utf-8",
    )
    settings._forget()

    assert main(["energy", unmeasured.id]) == 0
    out = capsys.readouterr().out
    assert "not measured" in out
    assert "Measured:" not in out
    assert "Entered by user" not in out
    assert "Carbon intensity:" not in out
    assert "marginal" not in out
    assert "rental or cloud fee" not in out

    # Measured run with no price/carbon settings must not print carbon or rental statements.
    cfg_path.write_text("", encoding="utf-8")
    settings._forget()
    samples = [{"t": float(t), "m": {"gpu/power_w": 50.0}} for t in range(0, 1801, 2)]
    measured = _write_run(isolated, "20261117-100071-meas", samples)
    assert main(["energy", measured.id]) == 0
    meas_out = capsys.readouterr().out
    assert "Measured:" in meas_out
    assert "marginal" not in meas_out
    assert "rental or cloud fee" not in meas_out


def test_energy_json_follows_read_command_error_contract(
    isolated: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    samples = [{"t": float(t), "m": {"gpu/power_w": 50.0}} for t in range(0, 1801, 2)]
    r1 = _write_run(isolated, "20261117-100080-err1", samples, name="dup")
    _write_run(isolated, "20261117-100081-err2", samples, name="dup")

    assert main(["energy", "no-such-run", "--json"]) == 3
    captured = capsys.readouterr()
    doc = _strict_json(captured.out)
    assert set(doc) == {"error"}
    assert doc["error"]["kind"] == "not_found"
    assert doc["error"]["message"] in captured.err

    assert main(["energy", "dup", "--json"]) == 4
    captured = capsys.readouterr()
    doc = _strict_json(captured.out)
    assert doc["error"]["kind"] == "ambiguous"
    assert doc["error"]["message"] in captured.err

    assert main(["energy", r1.id, "--country", "Germny", "--json"]) == 1
    captured = capsys.readouterr()
    doc = _strict_json(captured.out)
    assert doc["error"]["kind"] == "error"
    assert "close matches" in doc["error"]["message"]
    assert doc["error"]["message"] in captured.err

    assert main(["energy", r1.id, "--price", "-1", "--json"]) == 2
    captured = capsys.readouterr()
    doc = _strict_json(captured.out)
    assert doc["error"]["kind"] == "usage"
    assert doc["error"]["message"] in captured.err

    with pytest.raises(SystemExit) as stopped:
        main(["energy", "--json"])
    assert stopped.value.code == 2
    captured = capsys.readouterr()
    doc = _strict_json(captured.out)
    assert doc["error"]["kind"] == "usage"
    assert "tt energy: error:" in captured.err


def test_a_very_small_energy_is_not_printed_as_zero() -> None:
    from training_tracker.launcher.energy_cli import fmt_energy

    assert fmt_energy(0.0000275) == "0.0275 Wh"
    assert fmt_energy(0.0103) == "0.0103 kWh (10.3 Wh)"
    assert fmt_energy(0.25) == "0.250 kWh"


@pytest.mark.parametrize(
    "source, label",
    [
        ("gpu_nvml", "NVML (NVIDIA)"),
        ("gpu_linux_amd", "amdgpu hwmon power file (Linux)"),
        ("gpu_adl", "ADL (Windows)"),
        (None, "not recorded"),
    ],
)
def test_sensor_and_stages(isolated, source, label):
    samples = [
        {"t": t, "m": {"gpu/power_w": 100}, **({"sensor": source} if source else {})}
        for t in range(11)
    ]
    reader = _write_run(isolated, "stages", samples)
    reader.paths.events.write_text(
        "".join(
            json.dumps({"type": kind, "t": t}) + "\n"
            for kind, t in [("run_start", 0), ("run_end", 2), ("resume", 8), ("run_end", 10)]
        ),
        encoding="utf-8",
    )
    result = gpu_energy(reader)
    assert result["sensor"] == label
    assert result["joules"] == 400
    assert [s["joules"] for s in result["stages"]] == [200, 200]
    assert sum(s["kwh"] for s in result["stages"]) == result["kwh"]


def test_a_sample_pair_across_the_edge_of_a_stretch_counts_for_the_part_inside(isolated):
    # The sampler is read every two seconds, and a training of a few seconds starts and ends
    # between two readings. Leaving such pairs out measured a three-second run as nothing.
    samples = [{"t": t, "m": {"gpu/power_w": w}} for t, w in [(0, 100), (2, 200), (4, 100)]]
    reader = _write_run(isolated, "short", samples)
    reader.paths.events.write_text(
        "".join(
            json.dumps({"type": kind, "t": t}) + "\n"
            for kind, t in [("run_start", 1), ("run_end", 3)]
        ),
        encoding="utf-8",
    )
    result = gpu_energy(reader)
    # From 1 s to 2 s the line runs from 150 W to 200 W, and from 2 s to 3 s back to 150 W.
    assert result["joules"] == pytest.approx(350)
    assert result["seconds_covered"] == pytest.approx(2)
    assert [s["joules"] for s in result["stages"]] == [pytest.approx(350)]
    assert result["stages"][0]["seconds_covered"] == pytest.approx(2)


def test_sampler_records_power_source():
    from training_tracker.probes import Sampler

    class FakeProbe:
        name = "gpu_nvml"

        def available(self):
            return True

        def sample(self, pid):
            return {"gpu/power_w": 100}

    records = []
    sampler = Sampler(records.append)
    sampler.probes = [FakeProbe()]
    sampler._tick()
    assert records[0]["sensor"] == "gpu_nvml"


def test_search_energy_old_record_and_saved_estimate(isolated):
    from training_tracker.launcher.sweep import search_energy

    reader = _write_run(
        isolated,
        "cut",
        [{"t": t, "m": {"gpu/power_w": 100}, "sensor": "gpu_nvml"} for t in range(11)],
    )
    reader.paths.config_json.write_text(json.dumps({"epochs": 6}), encoding="utf-8")
    record = {
        "metric": "score",
        "candidates": [
            {"id": 1, "run": "cut", "cuts": [{"kept": False, "epochs": 2}]},
            {"id": 2, "run": "missing", "cuts": []},
        ],
    }
    result = search_energy(record, {"runs": ["cut"]})
    assert result["candidates"][0]["joules"] == 1000
    assert result["candidates"][1]["sensor"] == "none"
    assert result["total"]["joules"] == 1000
    assert result["noise"]["joules"] == 1000
    assert result["candidates_measured"] == 1
    assert result["saved_estimate"]["kwh"] == pytest.approx(2000 / 3_600_000)


def test_search_audit_confirmation_cost_and_cli(isolated, capsys):
    from training_tracker.launcher import sweep, sweep_cli

    reader = _write_run(
        isolated,
        "audit",
        [{"t": t, "m": {"gpu/power_w": 100}, "sensor": "gpu_nvml"} for t in range(11)],
    )
    reader.paths.config_json.write_text('{"epochs": 4}', encoding="utf-8")
    reader.paths.events.write_text(
        "".join(
            json.dumps({"type": kind, "t": t}) + "\n"
            for kind, t in [("run_start", 0), ("run_end", 2), ("resume", 8), ("run_end", 10)]
        ),
        encoding="utf-8",
    )
    reader.paths.scalars.write_text(
        "".join(
            json.dumps({"step": i, "t": t, "m": {"score": i / 10}}) + "\n"
            for i, t in enumerate([1, 2, 9, 10], 1)
        ),
        encoding="utf-8",
    )
    _write_run(
        isolated,
        "confirm",
        [{"t": t, "m": {"gpu/power_w": 100}, "sensor": "gpu_adl"} for t in range(11)],
    )
    cfg = settings.global_config_path()
    cfg.parent.mkdir(parents=True, exist_ok=True)
    cfg.write_text(
        "[energy]\nprice_per_kwh = 0.25\ng_co2e_per_kwh = 200\n"
        'currency = "GBP"\nother_watts = 100\n',
        encoding="utf-8",
    )
    settings._forget()
    record = {
        "schema": 1,
        "id": "legacy",
        "kind": "search",
        "state": "done",
        "metric": "score",
        "mode": "max",
        "cuts": [2],
        "seed_key": "seed",
        "candidates": [
            {
                "id": 1,
                "params": {},
                "run": "audit",
                "audit": True,
                "cuts": [{"epochs": 2, "value": 0.2, "kept": False}],
                "final": {"epochs": 4, "value": 0.4},
            }
        ],
        "confirm": [{"candidate": 1, "seed": 1, "run": "confirm", "value": 0.4}],
    }
    result = sweep.report(record)["energy"]
    assert result["training"]["joules"] == 200
    assert result["audit"]["joules"] == 200
    assert result["confirmation"]["joules"] == 1000
    assert result["total"]["joules"] == 1400
    assert result["account"]["cost"] == pytest.approx(2800 / 3_600_000 * 0.25)
    assert result["account"]["co2e_g"] == pytest.approx(2800 / 3_600_000 * 200)
    assert result["saved_estimate"]["candidates"] == 0
    sweep.save(record)
    assert sweep_cli._report(["legacy", "--json"]) == 0
    assert json.loads(capsys.readouterr().out)["report"]["energy"]["total"]["joules"] == 1400
    assert sweep_cli._report(["legacy"]) == 0
    text = capsys.readouterr().out
    assert "NVML (NVIDIA)" in text and "ADL (Windows)" in text
    assert "for 1 of 1 candidates" in text
    assert "GPU only, not wall power" in text
    assert "estimate from each candidate's pace before the cut" in text
    assert "yearly average" in text and "rental or cloud fee" in text


@pytest.mark.parametrize("command", ["energy", "show", "compare"])
def test_energy_commands_name_sensor_in_text_and_json(isolated, capsys, command):
    reader = _write_rich_run(
        isolated,
        "20261117-100000-sens",
        [{"t": t, "m": {"gpu/power_w": 100}, "sensor": "gpu_nvml"} for t in range(11)],
        backend=_gpu_backend(),
    )
    argv = [command, reader.id]
    if command == "compare":
        argv.append(reader.id)
    assert main(argv) == 0
    text = capsys.readouterr().out
    assert "NVML (NVIDIA)" in text
    assert "GPU only, not wall power" in text
    assert main([*argv, "--json"]) == 0
    assert "NVML (NVIDIA)" in capsys.readouterr().out


@pytest.mark.parametrize(
    "events", [[], [("resume", 8)], [("run_end", 10)], [("run_start", 0), ("resume", 8)]]
)
def test_energy_incomplete_history_keeps_legacy_integration(isolated, events):
    reader = _write_run(
        isolated, "incomplete", [{"t": t, "m": {"gpu/power_w": 100}} for t in range(11)]
    )
    reader.paths.events.write_text(
        "".join(json.dumps({"type": kind, "t": t}) + "\n" for kind, t in events), encoding="utf-8"
    )
    result = gpu_energy(reader)
    assert result["stages"] == []
    assert result["joules"] == 1000


def test_audit_split_without_events_is_explicit(isolated):
    from training_tracker.launcher.sweep import search_energy

    _write_run(isolated, "legacy-audit", [{"t": t, "m": {"gpu/power_w": 100}} for t in range(11)])
    result = search_energy(
        {
            "metric": "score",
            "candidates": [
                {
                    "id": 1,
                    "audit": True,
                    "run": "legacy-audit",
                    "cuts": [{"kept": False, "epochs": 2}],
                },
                {"id": 2, "audit": True, "cuts": []},
            ],
        }
    )
    assert result["audit_split_complete"] is False
    assert result["audit"]["kwh"] is None
    assert result["total"]["joules"] == result["training"]["joules"] == 1000


def test_two_samples_an_hour_apart_are_a_gap_when_the_run_asked_for_two_seconds(
    isolated: Path,
) -> None:
    samples = [
        {"t": 0.0, "m": {"gpu/power_w": 200.0}},
        {"t": 3600.0, "m": {"gpu/power_w": 200.0}},
    ]
    reader = _write_run(isolated, "20261117-100010-eeee", samples)
    reader.paths.provenance_json.write_text(
        json.dumps({"settings": {"capture": {"telemetry_interval": 2.0}}}), encoding="utf-8"
    )
    result = gpu_energy(RunReader(reader.paths.root))
    assert result["seconds_not_covered"] == pytest.approx(3600.0)
    assert not result["joules"]


def test_a_sampler_slower_than_it_was_asked_to_be_is_still_one_record(isolated: Path) -> None:
    samples = [{"t": float(t), "m": {"gpu/power_w": 100.0}} for t in range(0, 601, 60)]
    reader = _write_run(isolated, "20261117-100011-ffff", samples)
    reader.paths.provenance_json.write_text(
        json.dumps({"settings": {"capture": {"telemetry_interval": 2.0}}}), encoding="utf-8"
    )
    result = gpu_energy(RunReader(reader.paths.root))
    assert result["seconds_covered"] == pytest.approx(600.0)
    assert result["joules"] == pytest.approx(60_000.0)


def test_three_samples_from_a_slow_sampler_are_one_record(isolated: Path) -> None:
    samples = [{"t": float(t), "m": {"gpu/power_w": 100.0}} for t in (0, 60, 120)]
    reader = _write_run(isolated, "20261117-100012-abab", samples)
    reader.paths.provenance_json.write_text(
        json.dumps({"settings": {"capture": {"telemetry_interval": 2.0}}}), encoding="utf-8"
    )
    result = gpu_energy(RunReader(reader.paths.root))
    assert result["seconds_covered"] == pytest.approx(120.0)


def test_coverage_is_of_the_time_trained_not_of_a_pause_between_sessions(isolated: Path) -> None:
    from training_tracker.store.energy import coverage

    stamps = [*range(0, 61, 2), *range(36060, 36121, 2)]
    samples = [{"t": float(t), "m": {"gpu/power_w": 100.0}} for t in stamps]
    reader = _write_run(isolated, "paused", samples, started_at=0.0, ended_at=36120.0)
    reader.paths.events.write_text(
        "".join(
            json.dumps({"type": kind, "t": t}) + "\n"
            for kind, t in [
                ("run_start", 0),
                ("run_end", 60),
                ("resume", 36060),
                ("run_end", 36120),
            ]
        ),
        encoding="utf-8",
    )
    gpu = gpu_energy(reader)
    assert gpu["seconds_covered"] == pytest.approx(120)
    duration, ratio = coverage(reader, gpu)
    assert duration == pytest.approx(36120) and ratio == pytest.approx(1.0)

    # Time inside a stretch that no sample reached still counts as missed.
    half = _write_run(
        isolated,
        "half",
        [{"t": float(t), "m": {"gpu/power_w": 100.0}} for t in range(0, 51, 2)],
        started_at=0.0,
        ended_at=100.0,
    )
    half.paths.events.write_text(
        "".join(
            json.dumps({"type": kind, "t": t}) + "\n"
            for kind, t in [("run_start", 0), ("run_end", 100)]
        ),
        encoding="utf-8",
    )
    assert coverage(half, gpu_energy(half))[1] == pytest.approx(0.5)


def test_no_energy_per_improvement_between_different_splits_or_reductions(
    isolated: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    samples = [{"t": float(t), "m": {"gpu/power_w": 50.0}} for t in range(0, 1801, 2)]

    def run(run_id: str, **declared: str) -> RunReader:
        reader = _write_rich_run(
            isolated,
            run_id,
            samples,
            backend=_gpu_backend(),
            primary="val/loss",
            direction="min",
            scalars={"val/loss": [1.0, 0.4]},
        )
        record = json.loads(reader.paths.declarations_json.read_text(encoding="utf-8"))
        record["metrics"]["val/loss"] = {"direction": "min", **declared}
        reader.paths.declarations_json.write_text(json.dumps(record), encoding="utf-8")
        return reader

    val = run("20261117-100050-sval", split="val")
    test = run("20261117-100051-stst", split="test")
    mean = run("20261117-100052-rmea", split="val", reduction="mean")
    total = run("20261117-100053-rsum", split="val", reduction="sum")
    same = run("20261117-100054-same", split="val")
    for left, right, why in (
        (val, test, "different splits for val/loss"),
        (mean, total, "different reductions for val/loss"),
    ):
        assert main(["compare", left.id, right.id]) == 0
        out = capsys.readouterr().out
        assert why in out and "Wh per " not in out
    assert main(["compare", val.id, same.id]) == 0
    assert "Wh per " in capsys.readouterr().out


def test_a_pause_between_sessions_is_not_the_sampling_interval(isolated: Path) -> None:
    # Four short sessions an hour apart, and only one of them has two samples. The
    # pauses outnumber the intervals inside a session; taken as ordinary, a pair across a
    # pause was no gap, and the seconds of a session on either side of it were counted
    # as measured.
    stamps = [5, 3605, 7205, 7207, 10805]
    samples = [{"t": float(t), "m": {"gpu/power_w": 100.0}} for t in stamps]
    reader = _write_run(isolated, "pauses", samples, started_at=0.0, ended_at=10810.0)
    reader.paths.events.write_text(
        "".join(
            json.dumps({"type": kind, "t": t}) + "\n"
            for kind, t in [
                ("run_start", 0),
                ("run_end", 10),
                ("resume", 3600),
                ("run_end", 3610),
                ("resume", 7200),
                ("run_end", 7210),
                ("resume", 10800),
                ("run_end", 10810),
            ]
        ),
        encoding="utf-8",
    )
    gpu = gpu_energy(reader)
    assert gpu["seconds_covered"] == pytest.approx(2)
    assert gpu["joules"] == pytest.approx(200)
    assert gpu["seconds_not_covered"] == pytest.approx(28)


def test_one_sample_a_session_falls_back_on_the_interval_asked_for(isolated: Path) -> None:
    stamps = [5, 3605, 7205]
    samples = [{"t": float(t), "m": {"gpu/power_w": 100.0}} for t in stamps]
    reader = _write_run(isolated, "sparse", samples, started_at=0.0, ended_at=7210.0)
    reader.paths.events.write_text(
        "".join(
            json.dumps({"type": kind, "t": t}) + "\n"
            for kind, t in [
                ("run_start", 0),
                ("run_end", 10),
                ("resume", 3600),
                ("run_end", 3610),
                ("resume", 7200),
                ("run_end", 7210),
            ]
        ),
        encoding="utf-8",
    )
    reader.paths.provenance_json.write_text(
        json.dumps({"settings": {"capture": {"telemetry_interval": 2.0}}}), encoding="utf-8"
    )
    gpu = gpu_energy(RunReader(reader.paths.root))
    assert not gpu["joules"] and not gpu["seconds_covered"]


def test_a_slow_sampler_whose_samples_bracket_the_one_session_is_one_record(isolated: Path) -> None:
    # No pair lies wholly inside the session, and none has a later session's start in it.
    samples = [{"t": float(t), "m": {"gpu/power_w": 100.0}} for t in (0, 60, 120)]
    reader = _write_run(isolated, "bracket", samples, started_at=5.0, ended_at=115.0)
    reader.paths.events.write_text(
        json.dumps({"type": "run_start", "t": 5})
        + "\n"
        + json.dumps({"type": "run_end", "t": 115})
        + "\n",
        encoding="utf-8",
    )
    reader.paths.provenance_json.write_text(
        json.dumps({"settings": {"capture": {"telemetry_interval": 2.0}}}), encoding="utf-8"
    )
    gpu = gpu_energy(RunReader(reader.paths.root))
    assert gpu["seconds_covered"] == pytest.approx(110)
    assert gpu["joules"] == pytest.approx(11_000)


def test_one_sample_a_session_measures_nothing_when_no_interval_was_recorded(
    isolated: Path,
) -> None:
    samples = [{"t": float(t), "m": {"gpu/power_w": 100.0}} for t in (5, 3605, 7205)]
    reader = _write_run(isolated, "sparse-unasked", samples, started_at=0.0, ended_at=7210.0)
    reader.paths.events.write_text(
        "".join(
            json.dumps({"type": kind, "t": t}) + "\n"
            for kind, t in [
                ("run_start", 0),
                ("run_end", 10),
                ("resume", 3600),
                ("run_end", 3610),
                ("resume", 7200),
                ("run_end", 7210),
            ]
        ),
        encoding="utf-8",
    )
    gpu = gpu_energy(reader)
    assert not gpu["joules"] and not gpu["seconds_covered"]
    assert gpu["seconds_not_covered"] == pytest.approx(20)


def test_a_resumed_sessions_sampler_that_started_before_the_resume_is_measured(
    isolated: Path,
) -> None:
    # Under the launcher the sampler runs before the script writes `resume`: the pair
    # around that moment is an ordinary interval of the new sampler, not the pause.
    stamps = [0, 4, 8, 98, 102, 106, 110]
    samples = [{"t": float(t), "m": {"gpu/power_w": 100.0}} for t in stamps]
    reader = _write_run(isolated, "early-sampler", samples, started_at=0.0, ended_at=110.0)
    reader.paths.events.write_text(
        "".join(
            json.dumps({"type": kind, "t": t}) + "\n"
            for kind, t in [("run_start", 0), ("run_end", 10), ("resume", 100), ("run_end", 110)]
        ),
        encoding="utf-8",
    )
    gpu = gpu_energy(reader)
    assert gpu["stages"][1]["joules"] == pytest.approx(1000)
    assert gpu["stages"][1]["seconds_covered"] == pytest.approx(10)
    # The pause itself, 8 to 98, is still a gap: two seconds of the first session.
    assert gpu["seconds_not_covered"] == pytest.approx(2)


def _events(reader, pairs) -> None:
    reader.paths.events.write_text(
        "".join(json.dumps({"type": kind, "t": t}) + "\n" for kind, t in pairs),
        encoding="utf-8",
    )


def test_the_last_sample_after_a_session_is_not_joined_to_the_next_sessions(isolated) -> None:
    # The first session's sampler takes one more sample after the run ended, at 11.
    stamps = [0, 2, 4, 6, 8, 10, 11, 19, 21, 23, 25, 27, 29]
    samples = [{"t": float(t), "m": {"gpu/power_w": 100.0}} for t in stamps]
    reader = _write_run(isolated, "idle-tail", samples, started_at=0.0, ended_at=30.0)
    _events(reader, [("run_start", 0), ("run_end", 10), ("resume", 13), ("run_end", 30)])
    gpu = gpu_energy(reader)
    assert gpu["seconds_covered"] == pytest.approx(20)
    assert gpu["joules"] == pytest.approx(2000)
    assert gpu["seconds_not_covered"] == pytest.approx(6)


def test_a_sample_taken_before_the_resume_does_not_make_the_pause_an_interval(isolated) -> None:
    # Each later session's sampler takes its first sample five seconds before `resume`.
    stamps = [5, 3610, 3620, 7225, 7235]
    samples = [{"t": float(t), "m": {"gpu/power_w": 200.0}} for t in stamps]
    reader = _write_run(isolated, "early-sampler", samples, started_at=0.0, ended_at=7240.0)
    _events(
        reader,
        [
            ("run_start", 0),
            ("run_end", 10),
            ("resume", 3615),
            ("run_end", 3625),
            ("resume", 7230),
            ("run_end", 7240),
        ],
    )
    gpu = gpu_energy(reader)
    # Thirty seconds of training and five samples: the hours between are no measurement.
    # With no two samples of one sampler, nothing says what its interval is, so nothing
    # is joined: the old account drew a line from 5 to 3610 and counted 5 to 10 by it.
    assert gpu["seconds_covered"] == pytest.approx(0)
    assert gpu["seconds_not_covered"] == pytest.approx(20)


def test_sessions_whose_times_go_backwards_are_no_stages(isolated) -> None:
    from training_tracker.store.energy import training_stages

    samples = [{"t": float(t), "m": {"gpu/power_w": 100.0}} for t in (100, 110, 120, 130)]
    reader = _write_run(isolated, "clock-back", samples, started_at=100.0, ended_at=130.0)
    _events(reader, [("run_start", 110), ("run_end", 130), ("resume", 100), ("run_end", 120)])
    assert training_stages(reader) == []


def test_sessions_recorded_over_the_same_time_have_no_energy_total(isolated) -> None:
    # Two sessions of ten seconds each at 100 W, the second begun with the clock set back.
    stamps = [100, 105, 110, 105, 110, 115]
    samples = [{"t": float(t), "m": {"gpu/power_w": 100.0}} for t in stamps]
    reader = _write_run(isolated, "clock-back-total", samples, started_at=100.0, ended_at=115.0)
    _events(reader, [("run_start", 100), ("run_end", 110), ("resume", 105), ("run_end", 115)])
    gpu = gpu_energy(reader)
    # Summed as one stretch they came to 1,500 J over 15 s, for 2,000 J of training.
    assert gpu["measured"] is False and gpu["joules"] is None
    assert "over the same time" in gpu["reason"] and gpu["samples"] == 6


def test_sessions_apart_but_out_of_order_are_still_two_stretches(isolated) -> None:
    # The clock was set back ten minutes between two sessions that share no time.
    stamps = [*range(1000, 1101, 10), *range(500, 601, 10)]
    samples = [{"t": float(t), "m": {"gpu/power_w": 100.0}} for t in stamps]
    reader = _write_run(isolated, "clock-back-apart", samples, started_at=500.0, ended_at=1100.0)
    _events(reader, [("run_start", 1000), ("run_end", 1100), ("resume", 500), ("run_end", 600)])
    gpu = gpu_energy(reader)
    assert gpu["measured"] is True and gpu["joules"] == pytest.approx(20000)
    assert gpu["seconds_covered"] == pytest.approx(200)


def test_a_sample_taken_in_the_pause_is_not_joined_to_the_session_before(isolated) -> None:
    # The second session's sampler takes its first sample, idle, before `resume` at 18.
    watts = [(t, 200.0) for t in (0, 2, 4, 6, 8)] + [(16.5, 20.0)]
    watts += [(t, 200.0) for t in (18.5, 20.5, 22.5, 24.5, 26.5)]
    samples = [{"t": float(t), "m": {"gpu/power_w": w}} for t, w in watts]
    reader = _write_run(isolated, "idle-head", samples, started_at=0.0, ended_at=28.0)
    _events(reader, [("run_start", 0), ("run_end", 10), ("resume", 18), ("run_end", 28)])
    gpu = gpu_energy(reader)
    # 0 to 8 and 18.5 to 26.5 at 200 W, and the half second the new sampler's first
    # interval covers. A line from 8 to the idle sample used to count 8 to 10 as well.
    assert gpu["joules"] == pytest.approx(1600 + 1600 + 0.5 * (155 + 200) * 0.5)
    assert gpu["seconds_not_covered"] == pytest.approx(2)


def test_pauses_do_not_pass_for_the_usual_interval(isolated) -> None:
    # Three sessions; the later ones' samplers start a second before `resume`.
    stamps = [0, 2, 101, 102, 104, 203, 204, 206, 260, 262]
    samples = [{"t": float(t), "m": {"gpu/power_w": 100.0}} for t in stamps]
    reader = _write_run(isolated, "short-sessions", samples, started_at=0.0, ended_at=262.0)
    _events(reader, [("run_start", 0), ("run_end", 2), ("resume", 102), ("run_end", 104),
                     ("resume", 204), ("run_end", 262)])  # fmt: skip
    gpu = gpu_energy(reader)
    # The 54 s without a sample is a gap beside two-second intervals. The two pauses of
    # 99 s used to be counted among the intervals, and made it look ordinary.
    assert gpu["seconds_not_covered"] == pytest.approx(54)
    assert gpu["seconds_covered"] == pytest.approx(8)


def test_sessions_that_touch_at_one_instant_keep_the_intervals_beside_it(isolated) -> None:
    # Each sampler takes a sample at both of its ends, so the instant is there twice.
    stamps = [0, 2, 4, 6, 8, 10, 10, 12, 14, 16, 18, 20]
    samples = [{"t": float(t), "m": {"gpu/power_w": 100.0}} for t in stamps]
    reader = _write_run(isolated, "touching", samples, started_at=0.0, ended_at=20.0)
    _events(reader, [("run_start", 0), ("run_end", 10), ("resume", 10), ("run_end", 20)])
    gpu = gpu_energy(reader)
    assert gpu["joules"] == pytest.approx(2000)
    assert gpu["seconds_covered"] == pytest.approx(20)


def test_a_row_before_rows_left_out_at_midnight_ends_with_its_day() -> None:
    from training_tracker.store._daycache import row_seconds

    day = 1_700_006_400  # a UTC midnight
    # Quarter hours over two days, with 23:30 and 00:00 left out.
    stamps = [day + s for s in (82800, 83700, 85500, 86400 + 900, 86400 + 1800)]
    assert row_seconds(stamps) == [900, 1800, 900, 900, 900]


def test_the_last_row_of_a_day_does_not_reach_into_the_next() -> None:
    from training_tracker.store._daycache import row_seconds

    day = 1_700_006_400  # a UTC midnight
    assert day % 86400 == 0
    stamps = [day + hour * 3600 for hour in range(24)] + [day + 23 * 3600 + 2700]
    seconds = row_seconds(stamps)
    assert seconds[-2:] == [2700, 900]
    assert stamps[-1] + seconds[-1] == day + 86400
    # A day that ends on its ordinary step is as before.
    assert row_seconds(stamps[:-1])[-1] == 3600


def test_a_short_pause_beside_a_slow_sampler_is_still_two_samplers(isolated: Path) -> None:
    # The pause is under five of the sampler's intervals, so its length alone is no gap.
    stamps = [0, 600, 1200, 3700, 4300, 4900]
    samples = [{"t": float(t), "m": {"gpu/power_w": 100.0}} for t in stamps]
    reader = _write_run(isolated, "slow-pause", samples, started_at=0.0, ended_at=4900.0)
    reader.paths.events.write_text(
        "".join(
            json.dumps({"type": kind, "t": t}) + "\n"
            for kind, t in [
                ("run_start", 0),
                ("run_end", 1300),
                ("resume", 3600),
                ("run_end", 4900),
            ]
        ),
        encoding="utf-8",
    )
    gpu = gpu_energy(reader)
    assert gpu["joules"] == pytest.approx(240_000)
    assert gpu["seconds_covered"] == pytest.approx(2400)
    assert gpu["seconds_not_covered"] == pytest.approx(200)
