"""Price providers use recorded response shapes and in-memory network stand-ins only."""

from __future__ import annotations

import io
import json
import zipfile
from datetime import UTC, date, datetime
from http.client import IncompleteRead
from urllib.error import HTTPError, URLError
from urllib.parse import parse_qs, urlsplit

import pytest
from test_energy import _write_run

from training_tracker import settings
from training_tracker.launcher import sweep
from training_tracker.launcher.cli import main
from training_tracker.store import prices
from training_tracker.store.energy import energy_account, gpu_energy

OASIS_ERROR = """<?xml version="1.0" encoding="UTF-8"?>
<m:OASISReport xmlns:m="http://www.caiso.com/soa/OASISReport_v1.xsd">
<m:MessageHeader>
  <m:TimeDate>2026-11-18T16:34:35.066Z</m:TimeDate>
  <m:Source>OASIS</m:Source>
</m:MessageHeader>
<m:MessagePayload>
<m:RTO>
<m:name>CAISO</m:name>
<m:DISCLAIMER_ITEM>
<m:DISCLAIMER>The contents of these pages are subject to change without notice.</m:DISCLAIMER>
</m:DISCLAIMER_ITEM>
<m:ERROR>
<m:ERR_CODE>1000</m:ERR_CODE>
<m:ERR_DESC>No data returned for the specified selection</m:ERR_DESC>
</m:ERROR>
</m:RTO>
</m:MessagePayload>
</m:OASISReport>
"""

DAY = date(2026, 11, 18)
START = datetime(2026, 11, 18, tzinfo=UTC).timestamp()
SOURCE = "energy-charts:DE-LU"


@pytest.fixture(autouse=True)
def no_real_network(monkeypatch):
    def refuse(*args, **kwargs):
        pytest.fail("a test attempted an unstubbed price request")

    monkeypatch.setattr(prices, "urlopen", refuse)
    monkeypatch.setattr(prices, "build_opener", refuse)
    monkeypatch.delenv("TT_OFFLINE", raising=False)
    monkeypatch.setattr(prices.time, "time", lambda: START + 3600)


def charts(values=None):
    values = [108.86] * 96 if values is None else values
    return json.dumps(
        {
            "license_info": "CC BY 4.0 from Bundesnetzagentur | SMARD.de",
            "unix_seconds": [START + i * 900 for i in range(len(values))],
            "price": values,
            "unit": "EUR / MWh",
            "deprecated": False,
        }
    ).encode()


def network(monkeypatch, *bodies):
    answers = iter(bodies)
    calls = []

    def open_fake(request, timeout):
        assert timeout == 20
        assert request.get_header("User-agent") == prices.USER_AGENT
        calls.append(request.full_url)
        body = next(answers)
        if isinstance(body, Exception):
            raise body
        return io.BytesIO(body)

    monkeypatch.setattr(prices, "urlopen", open_fake)
    return calls


def zipped(name, body):
    handle = io.BytesIO()
    with zipfile.ZipFile(handle, "w", zipfile.ZIP_DEFLATED) as archive:
        archive.writestr(name, body)
    return handle.getvalue()


def test_energy_charts_parallel_arrays_null_negative_and_licence(monkeypatch):
    calls = network(monkeypatch, charts([108.86, None, -25]))
    result = prices.fetch_day(SOURCE, DAY)
    assert result["intervals"] == [
        (START, START + 900, 0.10886, "EUR"),
        (START + 1800, START + 2700, -0.025, "EUR"),
    ]
    assert result["complete"] is False
    assert "SMARD.de" in result["licence"]
    assert parse_qs(urlsplit(calls[0]).query) == {
        "bzn": ["DE-LU"],
        "start": ["2026-11-18"],
        "end": ["2026-11-19"],
    }


def test_energinet_utc_filter_and_eur(store, monkeypatch):
    configure(mirror="")
    body = {
        "total": 3,
        "dataset": "DayAheadPrices",
        "records": [
            {
                "TimeUTC": stamp,
                "TimeDK": "ignored",
                "PriceArea": "DK1",
                "DayAheadPriceEUR": 178,
                "DayAheadPriceDKK": 1330.5322,
            }
            for stamp in ("2026-11-17T23:45:00", "2026-11-18T00:00:00", "2026-11-19T00:00:00")
        ],
    }
    calls = network(monkeypatch, json.dumps(body).encode())
    result = prices.fetch_day("energinet:DK1", DAY)
    assert result["intervals"] == [(START, START + 900, 0.178, "EUR")]
    assert "Source: Energinet" in result["licence"]
    query = parse_qs(urlsplit(calls[0]).query)
    assert query["start"] == ["2026-11-17T00:00"]
    assert query["end"] == ["2026-11-20T00:00"]
    assert json.loads(query["filter"][0]) == {"PriceArea": ["DK1"]}


def octopus_result(start, end, value):
    return {
        "value_exc_vat": 99,
        "value_inc_vat": value,
        "valid_from": start,
        "valid_to": end,
        "payment_method": None,
    }


def test_octopus_vat_pence_pagination_and_sorting(monkeypatch):
    source = "octopus-agile:AGILE-24-10-01:A"
    url = prices._url("octopus-agile", "AGILE-24-10-01:A", DAY).split("?")[0]
    bodies = [
        {
            "count": 2,
            "next": url + "?page=2",
            "previous": None,
            "results": [octopus_result("2026-11-18T00:30:00Z", "2026-11-18T01:00:00Z", 29.72)],
        },
        {
            "next": None,
            "results": [octopus_result("2026-11-18T00:00:00Z", "2026-11-18T00:30:00Z", -1)],
        },
    ]
    calls = network(monkeypatch, *(json.dumps(b).encode() for b in bodies))
    result = prices.fetch_day(source, DAY)
    assert len(calls) == 2
    assert result["intervals"][0] == (START, START + 1800, -0.01, "GBP")
    assert result["intervals"][1][2] == pytest.approx(0.2972)
    assert result["kind"] == "retail tariff's unit rate (the standing charge is not in it)"


def test_untrusted_pagination_is_refused(monkeypatch):
    calls = network(
        monkeypatch, json.dumps({"results": [], "next": "https://example.invalid/prices"}).encode()
    )
    with pytest.raises(ValueError, match="untrusted"):
        prices.fetch_day("octopus-agile:AGILE-24-10-01:A", DAY)
    assert len(calls) == 1


def test_caiso_zip_csv_only_lmp_and_error_xml(monkeypatch):
    header = (
        "INTERVALSTARTTIME_GMT,INTERVALENDTIME_GMT,OPR_DT,OPR_HR,OPR_INTERVAL,"
        "NODE_ID_XML,NODE_ID,NODE,MARKET_RUN_ID,LMP_TYPE,XML_DATA_ITEM,"
        "PNODE_RESMRID,GRP_TYPE,POS,MW,GROUP\n"
    )
    rows = "".join(
        f"2026-11-18T11:00:00-00:00,2026-11-18T12:00:00-00:00,2026-11-18,4,0,node,node,node,DAM,{kind},item,node,grp,0,45.82977,grp\n"
        for kind in ("LMP", "MCE", "MCC", "MCL", "MGHG")
    )
    calls = network(
        monkeypatch,
        zipped("prices.csv", header + rows),
        zipped("error.xml", OASIS_ERROR),
        zipped("error.xml", "<unexpected/>"),
    )
    result = prices.fetch_day("caiso:TH_NP15_GEN-APND", DAY)
    assert len(result["intervals"]) == 1
    assert result["intervals"][0][:2] == (START + 39600, START + 43200)
    assert result["intervals"][0][2] == pytest.approx(0.04582977)
    assert result["intervals"][0][3] == "USD"
    assert parse_qs(urlsplit(calls[0]).query)["startdatetime"] == ["20261117T07:00-0000"]
    # Only the error's code and sentence are passed on, not the document around them.
    with pytest.raises(ValueError) as error:
        prices.fetch_day("caiso:TH_NP15_GEN-APND", DAY)
    assert str(error.value) == (
        "CAISO OASIS answered: 1000 No data returned for the specified selection"
    )
    with pytest.raises(ValueError, match="an error it did not name"):
        prices.fetch_day("caiso:TH_NP15_GEN-APND", DAY)


@pytest.mark.parametrize(
    "source",
    [
        "other:DK1",
        "energinet:../DK1",
        "energy-charts:DE LU",
        "caiso:NODE?x=1",
        "octopus-agile:AGILE-24-10-01:I",
        "octopus-agile:AGILE-24-10-01:O",
        "octopus-agile:AGILE-24-10-01:A:extra",
    ],
)
def test_source_validation_lists_providers_without_network(source):
    with pytest.raises(
        ValueError, match="providers: energy-charts, energinet, octopus-agile, caiso"
    ):
        prices.fetch_day(source, DAY)


@pytest.mark.parametrize(
    "body,source,match",
    [
        (b"x" * (prices.MAX_RESPONSE + 1), SOURCE, "2 MB"),
        (zipped("huge.csv", "x" * (prices.MAX_UNPACKED + 1)), "caiso:NODE", "oversized"),
    ],
)
def test_oversized_bodies_refused(monkeypatch, body, source, match):
    network(monkeypatch, body)
    with pytest.raises(ValueError, match=match):
        prices.fetch_day(source, DAY)


def test_retry_after_once_and_timeout(monkeypatch):
    error = HTTPError("https://example.invalid", 429, "rate limited", {"Retry-After": "2"}, None)
    sleeps = []
    monkeypatch.setattr(prices.time, "sleep", sleeps.append)
    calls = network(monkeypatch, error, charts())
    assert prices.fetch_day(SOURCE, DAY)["complete"]
    assert sleeps == [2]
    assert len(calls) == 2
    calls = network(monkeypatch, error, error)
    with pytest.raises(HTTPError):
        prices.fetch_day(SOURCE, DAY)
    assert len(calls) == 2
    network(monkeypatch, TimeoutError("timed out"))
    with pytest.raises(TimeoutError):
        prices.fetch_day(SOURCE, DAY)


def test_cache_complete_refresh_offline_and_atomic_file(store, monkeypatch, capsys):
    calls = network(monkeypatch, charts(), charts([-10] * 96))
    first = prices.get_day(SOURCE, DAY)
    assert first["complete"]
    assert prices.get_day(SOURCE, DAY)["fetched_at"] == first["fetched_at"]
    assert len(calls) == 1
    assert "fetched the price of 2026-11-18" in capsys.readouterr().err
    refreshed = prices.get_day(SOURCE, DAY, refresh=True)
    assert refreshed["intervals"][0][2] == -0.01
    monkeypatch.setenv("TT_OFFLINE", "true")
    assert prices.get_day(SOURCE, DAY, refresh=True) == json.loads(json.dumps(refreshed))
    assert prices.get_day(SOURCE, DAY.replace(day=19)) is None
    assert len(calls) == 2
    files = list((store / "cache" / "prices").glob("*.json"))
    assert len(files) == 1 and files[0].suffix == ".json"
    assert json.loads(files[0].read_text(encoding="utf-8"))["source"] == SOURCE
    assert capsys.readouterr().out == ""


def test_a_failed_attempt_is_retried_after_an_hour_and_not_before(store, monkeypatch, capsys):
    calls = network(monkeypatch, TimeoutError("timed out"), charts())
    assert prices.get_day(SOURCE, DAY) is None
    assert "no price of 2026-11-18 from Fraunhofer ISE Energy-Charts: timed out" in (
        capsys.readouterr().err
    )
    monkeypatch.setattr(prices.time, "time", lambda: START + 7199)
    assert prices.get_day(SOURCE, DAY) is None
    assert len(calls) == 1
    monkeypatch.setattr(prices.time, "time", lambda: START + 7201)
    assert prices.get_day(SOURCE, DAY)["complete"]
    assert len(calls) == 2


def test_a_partly_published_day_is_asked_for_again_after_six_hours(store, monkeypatch):
    calls = network(monkeypatch, charts([108.86, 100]), charts())
    first = prices.get_day(SOURCE, DAY)
    assert first["intervals"] and not first["complete"]
    monkeypatch.setattr(prices.time, "time", lambda: START + 3600 + 6 * 3600 - 1)
    assert not prices.get_day(SOURCE, DAY)["complete"]
    assert len(calls) == 1
    monkeypatch.setattr(prices.time, "time", lambda: START + 3600 + 6 * 3600 + 1)
    assert prices.get_day(SOURCE, DAY)["complete"]
    assert len(calls) == 2


def test_what_a_provider_has_long_after_a_day_is_taken_as_final(store, monkeypatch):
    # A day and a half after the day ended, a gap in it will not be filled.
    late = START + 86400 + 36 * 3600 + 10
    monkeypatch.setattr(prices.time, "time", lambda: late)
    calls = network(monkeypatch, charts([108.86, 100]))
    assert not prices.get_day(SOURCE, DAY)["complete"]
    monkeypatch.setattr(prices.time, "time", lambda: late + 30 * 86400)
    assert prices.get_day(SOURCE, DAY)["intervals"]
    assert len(calls) == 1


def test_a_provider_that_has_nothing_for_an_old_day_is_asked_once_a_day(store, monkeypatch):
    configure(mirror="")
    late = START + 86400 + 36 * 3600 + 10
    monkeypatch.setattr(prices.time, "time", lambda: late)
    empty = json.dumps({"total": 0, "records": []}).encode()
    calls = network(monkeypatch, empty, empty)
    with pytest.raises(ValueError, match="Energinet has no price for 2026-11-18"):
        prices.get_day("energinet:DK1", DAY, required=True)
    monkeypatch.setattr(prices.time, "time", lambda: late + 23 * 3600)
    assert prices.get_day("energinet:DK1", DAY) is None
    assert len(calls) == 1
    monkeypatch.setattr(prices.time, "time", lambda: late + 25 * 3600)
    assert prices.get_day("energinet:DK1", DAY) is None
    assert len(calls) == 2


def test_a_long_wait_asked_for_by_the_provider_is_not_slept_through(monkeypatch):
    error = HTTPError("https://example.invalid", 429, "rate limited", {"Retry-After": "120"}, None)
    sleeps = []
    monkeypatch.setattr(prices.time, "sleep", sleeps.append)
    calls = network(monkeypatch, error, charts())
    with pytest.raises(ValueError, match="asked for 120 s"):
        prices.fetch_day(SOURCE, DAY)
    assert sleeps == [] and len(calls) == 1


def test_a_mistyped_source_is_reported_and_does_not_stop_an_account(store):
    reader = _write_run(
        store, "mistyped", [{"t": START + t, "m": {"gpu/power_w": 100}} for t in (0, 2)]
    )
    account = energy_account(gpu_energy(reader), price_source="nowhere:XX", price_per_kwh=0.3)
    assert account["cost"] is None
    text = prices.describe(account["live_price"])
    assert "'nowhere:XX' cannot be used" in text and "energy-charts" in text


def test_an_account_names_its_days_without_carrying_their_intervals(store, monkeypatch):
    network(monkeypatch, charts())
    reader = _write_run(
        store, "days", [{"t": START + t, "m": {"gpu/power_w": 100}} for t in (0, 2)]
    )
    live = energy_account(gpu_energy(reader), price_source=SOURCE)["live_price"]
    day = live["days"][str(DAY)]
    assert day["intervals"] == 96 and day["complete"] is True
    assert day["mean_per_kwh"] == pytest.approx(0.10886)
    assert day["provider"] == "Fraunhofer ISE Energy-Charts"
    text = prices.describe(live)
    assert "Mean price applied: 0.10886 EUR/kWh; 100.0% of the energy priced by interval." in text
    assert "2026-11-18: fetched 2026-11-18 01:00 UTC." in text and "SMARD.de" in text


def configure(**values):
    path = settings.global_config_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        "[energy]\n" + "".join(f"{k} = {json.dumps(v)}\n" for k, v in values.items()),
        encoding="utf-8",
    )
    settings._forget()


def test_sample_arithmetic_adder_daily_mean_and_negative_cost(store, monkeypatch):
    reader = _write_run(
        store, "priced", [{"t": START + t, "m": {"gpu/power_w": 100}} for t in (0, 2, 4)]
    )
    entry = {
        "intervals": [[START, START + 2, -0.2, "EUR"], [START + 2, START + 3, 0.4, "EUR"]],
        "fetched_at": START,
        "licence": "test licence",
    }
    monkeypatch.setattr(prices, "get_day", lambda *a: entry)
    result = energy_account(
        gpu_energy(reader), price_source=SOURCE, other_watts=100, price_adder_per_kwh=0.1
    )
    # By the time it was used: 400 J at -0.1, 200 J at 0.5, and the last second, which no
    # interval covers, 200 J at the mean + adder. The mean is by time: two seconds at
    # -0.2 and one at 0.4 make 0, so 0.1 with the adder.
    assert result["cost"] == pytest.approx(80 / 3_600_000)
    assert live_mean(result) == pytest.approx(0.0)
    live = result["live_price"]
    assert live["interval_kwh"] == pytest.approx(600 / 3_600_000)
    assert live["daily_mean_kwh"] == pytest.approx(200 / 3_600_000)
    assert live["interval_fraction"] == pytest.approx(0.75)
    assert "plus the 0.1 per kWh you entered" in prices.describe(live)
    assert "not what a household pays" in prices.describe(live)
    entry["intervals"] = [[START, START + 5, -0.2, "EUR"]]
    result = energy_account(gpu_energy(reader), price_source=SOURCE)
    assert result["cost"] == pytest.approx(-80 / 3_600_000)


def live_mean(result):
    (day,) = result["live_price"]["days"].values()
    return day["mean_per_kwh"]


def test_missing_day_fallback_no_price_and_mixed_currencies(store, monkeypatch):
    reader = _write_run(
        store, "fallback", [{"t": START + t, "m": {"gpu/power_w": 100}} for t in (0, 2)]
    )
    monkeypatch.setattr(prices, "get_day", lambda *a: None)
    result = energy_account(
        gpu_energy(reader),
        price_source=SOURCE,
        price_per_kwh=0.3,
        currency="GBP",
        price_adder_per_kwh=1,
    )
    assert result["cost"] == pytest.approx(60 / 3_600_000)
    assert result["labels"]["price_per_kwh"] == "entered fallback"
    assert "the entered fallback price of 0.3 GBP/kWh was used" in prices.describe(
        result["live_price"]
    )
    assert result["live_price"]["missing_days"] == [str(DAY)]
    assert energy_account(gpu_energy(reader), price_source=SOURCE)["cost"] is None
    entry = {
        "intervals": [[START, START + 86400, 0.2, "EUR"]],
        "fetched_at": START,
        "licence": "test",
    }
    monkeypatch.setattr(prices, "get_day", lambda source, day: entry if day == DAY else None)
    live = prices.price_samples(
        [(START, 100, 1), (START + 86400, 100, 1)], SOURCE, 0.3, "GBP", None
    )
    assert live["cost"] is None
    text = prices.describe(live)
    assert "No price could be had for 2026-11-19" in text
    assert "the entered price is in GBP and the fetched one in EUR" in text
    assert "the cost is not computed" in text
    # The same currency in other letters is the same currency.
    for spelling in ("EUR", "eur"):
        live = prices.price_samples(
            [(START, 3_600_000, 1), (START + 86400, 3_600_000, 1)], SOURCE, 0.3, spelling, None
        )
        assert live["cost"] == pytest.approx(0.2 + 0.3)


def record(run_id):
    return {
        "schema": 1,
        "id": "price-search",
        "kind": "search",
        "state": "done",
        "metric": "score",
        "mode": "max",
        "cuts": [2],
        "seed_key": "seed",
        "candidates": [
            {"id": 1, "params": {}, "run": run_id, "cuts": [], "final": {"epochs": 2, "value": 0.2}}
        ],
        "confirm": [],
    }


@pytest.mark.parametrize("source", ["", SOURCE])
@pytest.mark.parametrize("as_json", [False, True])
def test_all_cost_commands_json_and_no_source_never_fetches(
    store, monkeypatch, capsys, source, as_json
):
    reader = _write_run(
        store, "priced", [{"t": START + t, "m": {"gpu/power_w": 100}} for t in (0, 2, 4)]
    )
    _write_run(store, "other", [{"t": START + t, "m": {"gpu/power_w": 100}} for t in (0, 2)])
    configure(price_source=source, price_per_kwh=0.3, currency="EUR")
    calls = network(monkeypatch, charts()) if source else []
    sweep.save(record(reader.id))
    for words in (
        ["energy", reader.id],
        ["show", reader.id],
        ["compare", reader.id, "other"],
        ["sweep", "report", "price-search"],
    ):
        assert main([*words, *(["--json"] if as_json else [])]) == 0
        captured = capsys.readouterr()
        if as_json:
            document = json.loads(captured.out)
            assert document
            assert "_price_samples" not in captured.out
        elif source:
            assert "wholesale day-ahead price" in captured.out
            assert "SMARD.de" in captured.out
    assert len(calls) == (1 if source else 0)


def test_price_text_json_overrides_and_no_source_guidance(store, monkeypatch, capsys):
    assert main(["price"]) == 0
    guidance = capsys.readouterr().out
    assert len(guidance.splitlines()) == 3 + len(prices.PROVIDERS)
    assert all(provider in guidance for provider in prices.PROVIDERS)
    assert main(["price", "--json"]) == 0
    assert json.loads(capsys.readouterr().out)["source"] is None
    configure(price_adder_per_kwh=0.1, currency="GBP")
    calls = network(monkeypatch, charts())
    args = ["price", "--source", SOURCE, "--date", str(DAY)]
    assert main(args) == 0
    out = capsys.readouterr()
    assert "mean      0.1089 EUR/kWh" in out.out and "96 intervals" in out.out
    assert "you add   0.1000 EUR/kWh" in out.out and "for cost  0.2089 EUR/kWh" in out.out
    assert "The day is complete and is not fetched again." in out.out
    assert "not what a household pays" in out.out and "SMARD.de" in out.out
    assert "fetched the price" in out.err
    assert main([*args, "--json"]) == 0
    document = json.loads(capsys.readouterr().out)
    assert document["mean_per_kwh"] == pytest.approx(0.10886)
    assert document["current_per_kwh"] == pytest.approx(0.10886)
    assert document["cost_price_per_kwh"] == pytest.approx(0.20886)
    assert document["currency"] == "EUR" and document["source"] == SOURCE
    assert settings.load().get("energy.price_source") == ""
    assert len(calls) == 1


@pytest.mark.parametrize(
    "args,code",
    [
        (["--source", "unknown:ZONE"], 2),
        (["--date", "bad", "--source", SOURCE], 2),
        (["--source", SOURCE], 1),
    ],
)
def test_price_errors_strict_json(store, monkeypatch, capsys, args, code):
    network(monkeypatch, TimeoutError("timed out"))
    assert main(["price", *args, "--json"]) == code
    output = capsys.readouterr()
    assert json.loads(output.out)["error"]["kind"] == ("usage" if code == 2 else "error")
    assert output.err


def test_negative_adder_setting_ignored_and_machine_settings(store, tmp_path, monkeypatch):
    configure(price_source=SOURCE, price_adder_per_kwh=-1)
    cfg = settings.load(quiet=True)
    assert cfg.get("energy.price_adder_per_kwh") is None
    assert any("price_adder_per_kwh" in warning for warning in cfg.warnings)
    project = tmp_path / "project"
    project.mkdir()
    (project / "tt.toml").write_text(
        '[energy]\nprice_source = "energinet:DK1"\nprice_adder_per_kwh = 0.2\n', encoding="utf-8"
    )
    monkeypatch.setenv("TT_PROJECT_DIR", str(project))
    cfg = settings.load(refresh=True, quiet=True)
    assert cfg.get("energy.price_source") == SOURCE
    assert cfg.get("energy.price_adder_per_kwh") is None


def test_busy_cache_never_fetches(store, monkeypatch):
    monkeypatch.setattr(prices, "_try_lock", lambda fd: False)
    assert prices.get_day(SOURCE, DAY) is None
    with pytest.raises(ValueError, match="another command is fetching"):
        prices.get_day(SOURCE, DAY, required=True)


@pytest.mark.parametrize("value", ["1", "TRUE", "yes", "On"])
def test_offline_true_values_do_not_fetch_or_create_cache(store, monkeypatch, value):
    monkeypatch.setenv("TT_OFFLINE", value)
    assert prices.get_day(SOURCE, DAY, refresh=True) is None
    assert not (store / "cache" / "prices").exists()


def test_refresh_failure_keeps_existing_intervals_and_error_zip_reaches_cli(
    store, monkeypatch, capsys
):
    network(monkeypatch, charts([100, 200]), TimeoutError("timed out"))
    first = prices.get_day(SOURCE, DAY)
    retained = prices.get_day(SOURCE, DAY, refresh=True)
    assert retained["intervals"] == json.loads(json.dumps(first["intervals"]))
    assert retained["error"] == "timed out"
    network(monkeypatch, zipped("error.xml", OASIS_ERROR))
    capsys.readouterr()
    assert main(["price", "--source", "caiso:NODE", "--date", str(DAY), "--json"]) == 1
    captured = capsys.readouterr()
    message = json.loads(captured.out)["error"]["message"]
    assert message == (
        "tt price: CAISO OASIS answered: 1000 No data returned for the specified selection."
    )
    # The reason is given once, by the command, and not a second time by the fetch.
    assert "no price of" not in captured.err


def test_expanded_market_windows_filter_to_complete_utc_day(monkeypatch):
    # The original date-only chart response starts at 23:00 on the preceding UTC day.
    body = json.loads(charts())
    body["unix_seconds"] = [START - 3600 + i * 900 for i in range(192)]
    body["price"] = [100] * 192
    network(monkeypatch, json.dumps(body).encode())
    result = prices.fetch_day(SOURCE, DAY)
    assert result["complete"]
    assert len(result["intervals"]) == 96
    assert result["intervals"][0][0] == START
    assert result["intervals"][-1][1] == START + 86400


def test_explicit_energy_price_overrides_source_without_network(store, capsys):
    reader = _write_run(
        store, "manual", [{"t": START + t, "m": {"gpu/power_w": 100}} for t in (0, 2)]
    )
    configure(price_source=SOURCE)
    assert main(["energy", reader.id, "--price", "0.3", "--json"]) == 0
    account = json.loads(capsys.readouterr().out)["runs"][0]
    assert account["cost"] == pytest.approx(60 / 3_600_000)
    assert account["live_price"] is None


def test_truncated_http_response_uses_fallback(store, monkeypatch):
    network(monkeypatch, IncompleteRead(b"partial"))
    assert prices.get_day(SOURCE, DAY) is None


def test_negative_cost_text_preserves_small_amount():
    from training_tracker.launcher.energy_cli import fmt_cost

    assert fmt_cost(-0.05, "EUR") == "-0.0500 EUR"


def test_a_very_small_cost_keeps_two_digits_that_mean_something():
    from training_tracker.launcher.energy_cli import fmt_cost

    # A ten-second run at a wholesale price costs thousandths of a cent.
    assert fmt_cost(0.0000510219, "EUR") == "0.000051 EUR"
    assert fmt_cost(-0.0000087, "EUR") == "-0.0000087 EUR"
    assert fmt_cost(0.00099, None) == "0.00099"
    assert fmt_cost(0.001, "EUR") == "0.0010 EUR"
    assert fmt_cost(0.0, "EUR") == "0.00 EUR"


def test_several_runs_with_one_price_account_say_it_once(store, monkeypatch):
    live = {"source": SOURCE, "kind": "wholesale", "currency": "EUR"}
    other = {**live, "adder_per_kwh": 0.1}
    assert prices.describe_runs([("a", live), ("b", dict(live)), ("c", None)]) == [
        "Price: energy-charts:DE-LU, wholesale."
    ]
    assert prices.describe_runs([("a", live), ("b", other), ("c", live)]) == [
        "a, c: Price: energy-charts:DE-LU, wholesale.",
        "b: Price: energy-charts:DE-LU, wholesale, plus the 0.1 per kWh you entered.",
    ]
    assert prices.describe_runs([("a", None)]) == []


def test_a_very_small_emissions_figure_keeps_two_digits_that_mean_something():
    from training_tracker.launcher.energy_cli import fmt_co2e

    assert fmt_co2e(0.0000873) == "0.000087 g"
    assert fmt_co2e(0.0061) == "0.0061 g"
    assert fmt_co2e(0.06) == "0.06 g"
    assert fmt_co2e(12.34) == "12.3 g"
    assert fmt_co2e(0.0) == "0.0 g"


@pytest.mark.parametrize("zone", ["DK1", "DK2", "SE3"])
def test_enterprise_refuses_before_cache_or_request(tmp_path, monkeypatch, zone):
    configure(mirror="")
    source = f"energinet:{zone}"
    monkeypatch.setenv("TT_HOME", str(tmp_path))
    network(
        monkeypatch,
        json.dumps(
            {"records": [{"TimeUTC": str(DAY) + "T00:00:00", "DayAheadPriceEUR": 100}]}
        ).encode(),
    )
    assert prices.get_day(source, DAY)["intervals"]
    configure(use="enterprise", mirror="")

    def refuse(*args, **kwargs):
        pytest.fail("a refused source touched the cache or request")

    monkeypatch.setattr(prices, "_request", refuse)
    monkeypatch.setattr(prices._daycache, "get_day", refuse)
    for call in (prices.get_day, prices.fetch_day):
        with pytest.raises(ValueError) as error:
            call(source, DAY)
        problem = str(error.value)
        assert "energy.mirror" in problem
    reader = _write_run(
        tmp_path, "restricted", [{"t": START + t, "m": {"gpu/power_w": 100}} for t in (0, 2)]
    )
    account = energy_account(gpu_energy(reader), price_source=source)
    assert account["live_price"]["problem"] == problem
    assert account["cost"] is None


@pytest.mark.parametrize("use", ["personal", "enterprise"])
@pytest.mark.parametrize("as_json", [False, True])
def test_price_use_output(tmp_path, monkeypatch, capsys, use, as_json):
    monkeypatch.setenv("TT_HOME", str(tmp_path))
    configure(use=use, mirror="")
    calls = network(
        monkeypatch,
        json.dumps(
            {"records": [{"TimeUTC": str(DAY) + "T00:00:00", "DayAheadPriceEUR": 100}]}
        ).encode(),
    )
    args = ["price", "--source", "energinet:DK1", "--date", str(DAY)]
    status = main([*args, *(["--json"] if as_json else [])])
    captured = capsys.readouterr()
    if use == "enterprise":
        assert status == 1 and calls == []
        output = captured.out if as_json else captured.err
        assert "energy.mirror" in output
        if as_json:
            assert json.loads(output)
    else:
        assert status == 0 and len(calls) == 1
        if as_json:
            doc = json.loads(captured.out)
            assert doc["terms"] == prices.PROVIDERS["energinet"]["terms"]
            assert "prefers a mirror" in doc["mirror_notice"]
        else:
            assert "prefers a mirror" in captured.out
            assert "commercial reuse: yes" in captured.out


@pytest.mark.parametrize("as_json", [False, True])
def test_unmarked_output_identical_for_both_uses(tmp_path, monkeypatch, capsys, as_json):
    monkeypatch.setenv("TT_HOME", str(tmp_path))
    calls = network(monkeypatch, charts())
    outputs = []
    for use in ("personal", "enterprise"):
        configure(use=use, mirror="")
        assert (
            main(
                ["price", "--source", SOURCE, "--date", str(DAY), *(["--json"] if as_json else [])]
            )
            == 0
        )
        outputs.append(capsys.readouterr().out)
    assert outputs[0] == outputs[1]
    assert len(calls) == 1


@pytest.mark.parametrize("use", ["personal", "enterprise"])
def test_shared_use_rule(use):
    rule = prices._daycache.use_problem
    assert rule(prices.PROVIDERS["energy-charts"], {"use": use}) is None
    assert rule(prices.PROVIDERS["energinet"], {"use": use}) is None
    restricted = {"name": "Fake", "terms": {"personal_only": True, "note": "Personal only."}}
    assert (rule(restricted, {"use": use}) is None) == (use == "personal")
    assert rule(prices.PROVIDERS["energinet"], {}) is None


def mirror_record(monkeypatch, source=SOURCE):
    network(monkeypatch, charts())
    entry = prices.fetch_provider_day(source, DAY)
    return json.loads(json.dumps({**entry, "mirrored_at": START, "attribution": "Source: fake"}))


def mirror_network(monkeypatch, body):
    calls = []

    class Opener:
        def open(self, request, timeout):
            calls.append(request.full_url)
            if isinstance(body, Exception):
                raise body
            return io.BytesIO(body)

    monkeypatch.setattr(prices, "build_opener", lambda *args: Opener())
    return calls


@pytest.mark.parametrize("source", [SOURCE, "energinet:DK1"])
def test_mirror_first_and_provenance(store, monkeypatch, source):
    entry = mirror_record(monkeypatch)
    if source != SOURCE:
        provider, zone = prices.source_parts(source)
        entry.update(
            source=source,
            zone=zone,
            provider=prices.PROVIDERS[provider]["name"],
            terms=prices.PROVIDERS[provider]["terms"],
        )
    calls = mirror_network(monkeypatch, json.dumps(entry).encode())
    configure(mirror="https://mirror.invalid", use="enterprise")

    def refuse(*args):
        pytest.fail("mirror reader called provider")

    monkeypatch.setattr(prices, "_request", refuse)
    result = prices.get_day(source, DAY, required=True)
    assert calls == [f"https://mirror.invalid/v1/prices/{source.replace(':', '/')}/{DAY}.json"]
    assert result["origin"] == "mirror" and result["mirror"] == "https://mirror.invalid"
    account = prices.price_samples([(START, 100, 1)], source, None, None, None)
    assert account["days"][str(DAY)]["terms"] == entry["terms"]
    assert account["days"][str(DAY)]["mirror"] == "https://mirror.invalid"


@pytest.mark.parametrize("source,allowed", [(SOURCE, True), ("energinet:DK1", False)])
def test_mirror_missing_falls_back_unless_the_provider_asks_not_to(
    store, monkeypatch, source, allowed
):
    configure(mirror="https://mirror.invalid")
    calls = network(monkeypatch, charts())
    mirror_network(monkeypatch, HTTPError("https://mirror.invalid", 404, "missing", {}, None))
    if allowed:
        assert prices.fetch_day(source, DAY)["origin"] == "provider"
        assert len(calls) == 1
    else:
        with pytest.raises(ValueError, match="asks not to be called directly"):
            prices.fetch_day(source, DAY)
        assert calls == []


def test_mirror_missing_still_calls_a_provider_whose_wishes_are_not_confirmed(store, monkeypatch):
    # Setting a mirror must not take away a source that worked without one.
    assert prices.PROVIDERS["caiso"]["terms"]["direct_calls"] == "not confirmed"
    configure(mirror="https://mirror.invalid")
    mirror_network(monkeypatch, HTTPError("https://mirror.invalid", 404, "missing", {}, None))
    seen = []

    def provider_day(source, day, **kwargs):
        seen.append(source)
        return {"intervals": []}

    monkeypatch.setattr(prices, "fetch_provider_day", provider_day)
    assert prices.fetch_day("caiso:TH_NP15_GEN-APND", DAY)["origin"] == "provider"
    assert seen == ["caiso:TH_NP15_GEN-APND"]


def test_mirror_terms_of_another_version_are_accepted(store, monkeypatch):
    # A mirror is built by one version of the tracker and read by others.
    entry = mirror_record(monkeypatch)
    entry["terms"] = {**entry["terms"], "checked": "2027-01-01", "note": "Reworded since."}
    mirror_network(monkeypatch, json.dumps(entry).encode())
    configure(mirror="https://mirror.invalid")
    monkeypatch.setattr(prices, "_request", lambda *a: pytest.fail("provider called"))
    assert prices.fetch_day(SOURCE, DAY)["terms"]["checked"] == "2027-01-01"


@pytest.mark.parametrize(
    "field,value",
    [
        ("date", "2026-11-19"),
        ("zone", "DK1"),
        ("unit", "EUR/MWh"),
        ("complete", False),
        ("intervals", [[START, START + 86400, 2, "USD"]]),
        ("fetched_at", True),
        ("attribution", ""),
        ("terms", {}),
    ],
)
def test_invalid_mirror_refused_without_provider(store, monkeypatch, field, value):
    entry = mirror_record(monkeypatch)
    entry[field] = value
    configure(mirror="https://mirror.invalid")
    mirror_network(monkeypatch, json.dumps(entry).encode())
    monkeypatch.setattr(prices, "_request", lambda *a: pytest.fail("provider fallback"))
    with pytest.raises(ValueError, match="mirror"):
        prices.fetch_day(SOURCE, DAY)


def test_huge_mirror_and_cross_host_redirect_refused(store, monkeypatch):
    configure(mirror="https://mirror.invalid")
    mirror_network(monkeypatch, b" " * (prices.MAX_RESPONSE + 1))
    with pytest.raises(ValueError, match="exceeds"):
        prices.fetch_day(SOURCE, DAY)
    from urllib.request import Request

    with pytest.raises(ValueError, match="another host"):
        prices._MirrorRedirect().redirect_request(
            Request("https://mirror.invalid/file"),
            None,
            302,
            "found",
            {},
            "https://elsewhere.invalid/file",
        )
    assert "AGILE-24-10-01%3AA" in prices.mirror_url(
        "https://mirror.invalid", "octopus-agile:AGILE-24-10-01:A", DAY
    )


def test_source_plan_keeps_terms(store):
    from training_tracker.store import regions

    plan = regions.resolve("DEU/DE-LU")
    assert (
        regions.provenance(plan)["price"][0]["terms"] == prices.PROVIDERS["energy-charts"]["terms"]
    )


def test_mirror_machine_setting_ignored_in_project(store, tmp_path, monkeypatch):
    configure(mirror="https://machine.invalid")
    project = tmp_path / "project"
    project.mkdir()
    (project / "tt.toml").write_text(
        '[energy]\nmirror = "https://project.invalid"\n', encoding="utf-8"
    )
    monkeypatch.setenv("TT_PROJECT_DIR", str(project))
    assert settings.load(refresh=True).get("energy.mirror") == "https://machine.invalid"


def test_personal_only_refuses_even_with_mirror(store, monkeypatch):
    terms = {**prices.PROVIDERS["energy-charts"]["terms"], "personal_only": True}
    monkeypatch.setitem(prices.PROVIDERS["energy-charts"], "terms", terms)
    configure(use="enterprise", mirror="https://mirror.invalid")
    with pytest.raises(ValueError, match="kept for personal use"):
        prices.get_day(SOURCE, DAY)


@pytest.mark.parametrize("source", ["energinet:DK1", "energinet:DK2", SOURCE, "energinet:SE3"])
@pytest.mark.parametrize(
    "mirror",
    [
        None,
        "",
        "https://explicit.invalid",
        "https://raw.githubusercontent.com/waramos/reapoch-energy-data/main",
    ],
)
def test_mirror_selection(store, monkeypatch, source, mirror):
    if mirror is not None:
        configure(mirror=mirror)
    entry = mirror_record(monkeypatch)
    provider, zone = prices.source_parts(source)
    entry.update(
        source=source,
        zone=zone,
        provider=prices.PROVIDERS[provider]["name"],
        terms=prices.PROVIDERS[provider]["terms"],
    )
    calls = mirror_network(monkeypatch, json.dumps(entry).encode())
    direct = []

    def fetch(source, day):
        direct.append((source, day))
        return entry

    monkeypatch.setattr(prices, "fetch_provider_day", fetch)
    result = prices.fetch_day(source, DAY)
    expected = (
        mirror
        if mirror is not None
        else (
            settings.load().get("energy.mirror") if source in prices.DEFAULT_MIRROR_SOURCES else ""
        )
    )
    assert calls == ([f"{expected}/v1/prices/{provider}/{zone}/{DAY}.json"] if expected else [])
    assert direct == ([] if expected else [(source, DAY)])
    assert result["origin"] == ("mirror" if expected else "provider")


def test_default_mirror_permits_enterprise(store, monkeypatch):
    configure(use="enterprise")
    calls = mirror_network(
        monkeypatch, HTTPError("https://mirror.invalid", 404, "missing", {}, None)
    )
    with pytest.raises(ValueError, match="asks not to be called directly"):
        prices.fetch_day("energinet:DK2", DAY)
    assert len(calls) == 1


@pytest.mark.parametrize(
    "body,problem", [(b"{}", "mirror"), (URLError("unreachable"), "unreachable")]
)
def test_default_mirror_failure_reported_without_provider(
    store, monkeypatch, capsys, body, problem
):
    calls = mirror_network(monkeypatch, body)
    status = main(["price", "--source", "energinet:DK2", "--date", str(DAY)])
    assert status == 1
    assert problem in capsys.readouterr().err
    assert len(calls) == 1


@pytest.mark.parametrize("offline", [False, True])
def test_default_mirror_obeys_cache_and_offline(store, monkeypatch, offline):
    entry = mirror_record(monkeypatch)
    entry.update(
        source="energinet:DK2",
        zone="DK2",
        provider=prices.PROVIDERS["energinet"]["name"],
        terms=prices.PROVIDERS["energinet"]["terms"],
    )
    calls = mirror_network(monkeypatch, json.dumps(entry).encode())
    if offline:
        monkeypatch.setenv("TT_OFFLINE", "1")
        with pytest.raises(ValueError, match="TT_OFFLINE"):
            prices.get_day("energinet:DK2", DAY, required=True, refresh=True)
        assert calls == []
    else:
        prices.get_day("energinet:DK2", DAY, required=True)
        prices.get_day("energinet:DK2", DAY, required=True)
        assert len(calls) == 1


def test_energy_is_priced_by_the_time_it_was_used(monkeypatch):
    hour = 3600
    asked = []
    entry = {
        "intervals": [
            [START + n * hour, START + (n + 1) * hour, float(n), "EUR"] for n in (22, 23)
        ],
        "fetched_at": START,
        "licence": "test",
    }

    def get_day(source, day):
        asked.append(day)
        return entry if day == DAY else None

    monkeypatch.setattr(prices, "get_day", get_day)
    kwh = 3_600_000

    def cost(*stretches):
        return prices.price_samples(list(stretches), SOURCE, None, None, None)

    # Two seconds wholly inside one hour are priced at that hour, both ends of them.
    inside = cost((START + 23 * hour - 2, START + 23 * hour, kwh, kwh))
    assert inside["cost"] == pytest.approx(2 * 22.0)
    # A stretch across a price change is divided by time, not half and half: one second
    # before the change and three after.
    across = cost((START + 23 * hour - 1, START + 23 * hour + 3, kwh, kwh))
    assert across["cost"] == pytest.approx(1 * 22.0 + 3 * 23.0)
    # Rising power is divided as a straight line: 0 to 4 over four seconds is 0.5 in the
    # first second and 7.5 in the other three.
    rising = cost((START + 23 * hour - 1, START + 23 * hour + 3, 0, 4 * kwh))
    assert rising["cost"] == pytest.approx(0.5 * 22.0 + 7.5 * 23.0)
    # A stretch that ends at midnight belongs to its own day and asks for no other.
    del asked[:]
    last = cost((START + 24 * hour - 2, START + 24 * hour, kwh, kwh))
    assert last["cost"] == pytest.approx(2 * 23.0) and asked == [DAY]
    assert last["missing_days"] == []
    # One that crosses midnight is cut there: the part after it has no price.
    del asked[:]
    over = cost((START + 24 * hour - 1, START + 24 * hour + 1, kwh, kwh))
    assert len(asked) == 2 and over["cost"] is None
    assert over["missing_days"] == ["2026-11-19"]


def test_stretches_are_priced_at_each_interval_they_cross(monkeypatch):
    """Rows of uneven length on two days, an hour without one, and stretches across all."""

    def rows(first, gap):
        out = []
        for hour in range(24):
            a = first + hour * 3600
            if hour != gap:
                out.append([a, a + 900, float(2 * hour), "EUR"])
                out.append([a + 900, a + 3600, float(2 * hour + 1), "EUR"])
        return out

    days = {DAY: rows(START, gap=10), date(2026, 11, 19): rows(START + 86400, gap=None)}
    entries = {
        day: {"intervals": r, "fetched_at": START, "licence": "test"} for day, r in days.items()
    }
    monkeypatch.setattr(prices, "get_day", lambda source, day: entries.get(day))
    begin, end, kwh = START + 8 * 3600, START + 26 * 3600, 3_600_000
    pieces = [(a, min(a + 5000, end), kwh, kwh) for a in range(int(begin), int(end), 5000)]
    result = prices.price_samples(pieces, SOURCE, None, None, None)

    cost = sum(
        max(0.0, min(row[1], end) - max(row[0], begin)) * row[2]
        for row in days[DAY] + days[date(2026, 11, 19)]
    )
    # The hour without a price is priced at the day's mean.
    cost += 3600 * prices._mean_rate(days[DAY])
    assert result["cost"] == pytest.approx(cost)
    assert result["interval_kwh"] == pytest.approx(17 * 3600)
    assert result["daily_mean_kwh"] == pytest.approx(3600)


def _charts_without(*missing):
    kept = [i for i in range(96) if i not in missing]
    return json.dumps(
        {
            "license_info": "CC BY 4.0 from Bundesnetzagentur | SMARD.de",
            "unix_seconds": [START + i * 900 for i in kept],
            "price": [100.0 + i for i in kept],
            "unit": "EUR / MWh",
            "deprecated": False,
        }
    ).encode()


def test_a_stamp_energy_charts_leaves_out_is_a_gap_not_a_longer_price(monkeypatch):
    network(monkeypatch, _charts_without(5))
    result = prices.fetch_day(SOURCE, DAY)
    by_start = {row[0]: row for row in result["intervals"]}
    assert tuple(by_start[START + 4 * 900][:3]) == (START + 4 * 900, START + 5 * 900, 0.104)
    assert START + 5 * 900 not in by_start
    assert result["complete"] is False and len(result["intervals"]) == 95


def test_a_stamp_left_out_before_the_last_one_does_not_lose_the_day(monkeypatch):
    network(monkeypatch, _charts_without(94))
    result = prices.fetch_day(SOURCE, DAY)
    last = result["intervals"][-1]
    assert tuple(last[:2]) == (START + 95 * 900, START + 96 * 900)
    assert result["complete"] is False and len(result["intervals"]) == 95


def test_no_price_or_cost_is_labelled_that_is_not_there(store, monkeypatch):
    reader = _write_run(
        store, "unlabelled", [{"t": START + t, "m": {"gpu/power_w": 100}} for t in (0, 2)]
    )
    monkeypatch.setattr(prices, "get_day", lambda *a: None)
    result = energy_account(gpu_energy(reader), price_source=SOURCE)
    assert result["cost"] is None
    assert result["labels"]["price_per_kwh"] is None and result["labels"]["cost"] is None

    entry = {
        "intervals": [[START, START + 900, 0.2, "EUR"]],
        "fetched_at": START,
        "licence": "test licence",
    }
    monkeypatch.setattr(prices, "get_day", lambda *a: entry)
    plain = energy_account(gpu_energy(reader), price_source=SOURCE)
    assert plain["labels"]["cost"] == "measured + fetched"
    both = energy_account(gpu_energy(reader), price_source=SOURCE, other_watts=100)
    assert both["labels"]["price_per_kwh"] == "fetched"
    assert both["labels"]["cost"] == "measured + entered + fetched"


def _charts_stamps(stamps, values):
    return json.dumps(
        {
            "license_info": "CC BY 4.0 from Bundesnetzagentur | SMARD.de",
            "unix_seconds": stamps,
            "price": values,
            "unit": "EUR / MWh",
            "deprecated": False,
        }
    ).encode()


def test_a_day_that_changes_from_hours_to_quarter_hours_keeps_its_hours(monkeypatch):
    # Twelve hourly rows, then forty-eight quarter hours: the whole day has a price.
    stamps = [START + h * 3600 for h in range(12)]
    stamps += [START + 12 * 3600 + q * 900 for q in range(48)]
    network(monkeypatch, _charts_stamps(stamps, [100.0] * len(stamps)))
    result = prices.fetch_day(SOURCE, DAY)
    spans = [tuple(row[:2]) for row in result["intervals"]]
    assert spans[0] == (START, START + 3600) and spans[11][1] == START + 12 * 3600
    assert spans[12] == (START + 12 * 3600, START + 12 * 3600 + 900)
    assert sum(b - a for a, b in spans) == 86400 and result["complete"] is True


def test_a_day_that_changes_from_quarter_hours_to_hours_keeps_its_hours(monkeypatch):
    stamps = [START + q * 900 for q in range(48)]
    stamps += [START + 12 * 3600 + h * 3600 for h in range(12)]
    network(monkeypatch, _charts_stamps(stamps, [100.0] * len(stamps)))
    result = prices.fetch_day(SOURCE, DAY)
    spans = [tuple(row[:2]) for row in result["intervals"]]
    assert spans[47] == (START + 47 * 900, START + 48 * 900)
    assert spans[48] == (START + 12 * 3600, START + 13 * 3600)
    assert sum(b - a for a, b in spans) == 86400 and result["complete"] is True


def test_a_stamp_that_goes_back_is_refused_even_where_no_price_is_given():
    # The row without a price hid the step back, and the row after it reached over the day.
    stamps = [START, START + 900, START + 86400, START + 1800, START + 2700]
    with pytest.raises(ValueError, match="out of order"):
        prices._charts(_charts_stamps(stamps, [100.0, 100.0, None, 100.0, 100.0]))


def test_the_days_mean_price_is_by_time_not_by_row():
    # Twelve hours at 0.1 in one row and twelve at 0.3 in forty-eight: 0.2, not 0.296.
    rows = [[START, START + 12 * 3600, 0.1, "EUR"]]
    rows += [
        [START + 12 * 3600 + q * 900, START + 12 * 3600 + (q + 1) * 900, 0.3, "EUR"]
        for q in range(48)
    ]
    assert prices._mean_rate(rows) == pytest.approx(0.2)


def test_tt_price_gives_the_mean_by_time_as_an_account_does(store, monkeypatch, capsys):
    # Twelve hours at 0.1 in twelve rows and twelve at 0.3 in forty-eight: 0.2, not 0.26.
    stamps = [START + h * 3600 for h in range(12)]
    stamps += [START + 12 * 3600 + q * 900 for q in range(48)]
    network(monkeypatch, _charts_stamps(stamps, [100.0] * 12 + [300.0] * 48))
    assert main(["price", "--source", SOURCE, "--date", str(DAY), "--json"]) == 0
    document = json.loads(capsys.readouterr().out)
    assert document["mean_per_kwh"] == pytest.approx(0.2)
    assert document["cost_price_per_kwh"] == pytest.approx(0.2)
