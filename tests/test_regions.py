"""Offline region plans, yearly accounts and creation-time records."""

import json
from datetime import UTC, date, datetime
from urllib.error import HTTPError

import pytest
from test_energy import _write_run

from training_tracker import settings
from training_tracker._util import atomic_write_json
from training_tracker.launcher.cli import main
from training_tracker.store import grid, prices, regions
from training_tracker.store.energy import carbon_table, energy_account
from training_tracker.store.reader import RunReader


@pytest.fixture(scope="session")
def hardware_cache(tmp_path_factory):
    path = tmp_path_factory.mktemp("fake-hardware") / "hardware.json"
    path.write_text("{}", encoding="utf-8")
    return path


@pytest.fixture(autouse=True)
def no_network(monkeypatch):
    def refuse(*args, **kwargs):
        pytest.fail("unexpected network request")

    monkeypatch.setattr(prices, "urlopen", refuse)
    monkeypatch.setattr(grid, "urlopen", refuse)


def configure(**values):
    for key, value in values.items():
        settings.set_value(settings.global_config_path(), "energy." + key, value)
    settings._forget()


def reader(home):
    return _write_run(
        home, "20261118-100000-abcd", [{"t": t, "m": {"gpu/power_w": 100}} for t in range(0, 11, 2)]
    )


def test_shipped_catalogue():
    nodes = regions.load()
    assert len([n for n in nodes.values() if n["level"] != "zone"]) == len(carbon_table())
    assert len([n for n in nodes.values() if n["code"].startswith("GBR/")]) == 14
    for node in nodes.values():
        if node.get("price"):
            prices.source_parts(node["price"])
    assert regions.load() is nodes


@pytest.mark.parametrize(
    "query,code",
    [
        ("deu", "DEU"),
        ("deu/de-lu", "DEU/DE-LU"),
        ("gbr/13", "GBR/13"),
        ("United Kingdom", "GBR"),
        ("London", "GBR/13"),
        ("world", "WLD"),
    ],
)
def test_find(query, code):
    assert regions.find(query)["code"] == code


def test_close_matches_and_search():
    with pytest.raises(ValueError, match=r"close matches:.*London"):
        regions.find("Lond")
    assert regions.search("lOnDoN")[0]["code"] == "GBR/13"
    nodes = regions.search("")
    assert nodes[0]["code"] == "WLD"
    names = [n["name"] for n in nodes if n["level"] == "country"]
    assert names == sorted(names)


@pytest.mark.parametrize(
    "code,price,live,level",
    [
        ("DEU/DE-LU", "energy-charts:DE-LU", "energy-charts:de", "country"),
        ("GBR/13", None, "neso:13", "country"),
        ("DEU", None, "energy-charts:de", "country"),
        ("WLD", None, None, "world"),
    ],
)
def test_resolve(code, price, live, level):
    plan = regions.resolve(code)
    assert (plan["price"] or {}).get("source") == price
    assert (plan["mix"]["live"] or {}).get("source") == live
    assert plan["mix"]["yearly"]["level"] == level
    assert plan["region"]["path"][0]["code"] == "WLD"
    assert plan["region"]["path"][-1]["code"] == code


def test_missing_country_mix_uses_world(monkeypatch):
    original = regions.yearly_mix
    monkeypatch.setattr(
        regions, "yearly_mix", lambda code: None if code == "DEU" else original(code)
    )
    entry = regions.resolve("DEU/DE-LU")["mix"]["yearly"]
    assert entry["source"] == "ember:WLD"
    assert entry["level"] == "world"


@pytest.mark.parametrize("code", ["DEU", "WLD"])
def test_mix_normalisation_and_emissions_agree(store, code):
    mix = grid.yearly_mix(code)
    assert sum(r["share"] for r in mix["sources"]) == 1
    account = energy_account(reader(store), region=code)
    assert account["grid"]["emissions"]["g_co2e"] == pytest.approx(account["co2e_g"], rel=0.01)
    assert sum(r["kwh"] for r in account["grid"]["by_source"]) == pytest.approx(
        account["gpu"]["kwh"]
    )
    assert sum(account["grid"]["shares"].values()) == pytest.approx(1)
    assert grid.yearly_mix("UNKNOWN") is None


def test_missing_source_intensity():
    mix = {
        "sources": [
            {"source": "Wind", "share": 0.75, "g_co2e_per_kwh": 10},
            {"source": "Gas", "share": 0.25, "g_co2e_per_kwh": None},
        ]
    }
    result = grid.breakdown(2, mix)
    assert result["by_source"] == [
        {"source": "Wind", "share": 0.75, "kwh": 1.5, "g_co2e": 15},
        {"source": "Gas", "share": 0.25, "kwh": 0.5, "g_co2e": None},
    ]
    assert result["g_co2e"] is None
    assert result["g_co2e_per_kwh"] is None
    assert "Gas" in result["reason"]


def test_entered_intensity_and_region_over_country(store):
    result = energy_account(reader(store), region="GBR/13", country="DEU", g_co2e_per_kwh=99)
    assert result["g_co2e_per_kwh"] == 99
    assert result["grid"]["region"]["code"] == "GBR/13"
    assert result["grid"]["emissions"]["g_co2e"] == result["co2e_g"]
    assert "not the sum" in result["grid"]["emissions"]["method"]
    assert any("ignored" in hint for hint in result["hints"])
    result = energy_account(reader(store), region="GBR/13", country="DEU")
    assert result["table"]["iso3"] == "GBR"


def test_region_price_and_explicit_price_source(store, monkeypatch):
    seen = []

    def fake(samples, source, *args):
        seen.append(source)
        return {
            "source": source,
            "cost": 1,
            "mean_price_per_kwh": 0.5,
            "currency": "EUR",
            "days": {},
            "fallback_kwh": 0,
        }

    monkeypatch.setattr(prices, "price_samples", fake)
    result = energy_account(reader(store), region="DEU/DE-LU")
    assert seen == ["energy-charts:DE-LU"]
    assert result["live_price"]["from_region"] is True
    result = energy_account(reader(store), region="DEU/DE-LU", price_source="energinet:DK1")
    assert seen[-1] == "energinet:DK1"
    assert "from_region" not in result["live_price"]


def regions_price(code):
    try:
        return regions.resolve(code)["price"]
    except ValueError:
        return None


def test_the_region_an_imported_run_brings_fetches_no_price(store, monkeypatch):
    """Looking at a run from someone else must not send a request nobody here asked for."""
    seen = []

    def fake(samples, source, *args):
        seen.append(source)
        return {"source": source, "cost": 1, "mean_price_per_kwh": 0.5, "currency": "EUR",
                "days": {}, "fallback_kwh": 0}  # fmt: skip

    monkeypatch.setattr(prices, "price_samples", fake)
    run = reader(store)
    grid = {"schema_version": 2, "created_at": 1, "settings": {"region": "DEU/DE-LU"}}
    atomic_write_json(run.paths.grid_json, grid)
    # The control: a run recorded here has the region its owner chose.
    energy_account(run)
    assert seen == ["energy-charts:DE-LU"]
    atomic_write_json(run.paths.launch_json, {"imported": True})
    run = RunReader(run.paths.root)
    result = energy_account(run)
    assert seen == ["energy-charts:DE-LU"] and result["cost"] is None
    assert result["table"]["iso3"] == "DEU"
    assert any("no price was fetched" in hint for hint in result["hints"])
    # With a region of one's own, or one named for this run, prices have been asked for.
    energy_account(run, region="USA/CAISO-NP15")
    energy_account(run, region="DEU/DE-LU", location_override=True)
    assert len(seen) == 3
    # One that has no price zone, or is none, has never asked for any.
    for here in ("GBR/13", "WLD", "nowhere", " "):
        assert regions_price(here) is None
        energy_account(run, region=here)
    assert len(seen) == 3


def test_bad_configured_region_is_reported(store, capsys):
    configure(region="GBX")
    run = reader(store)
    assert main(["energy", run.id, "--json"]) == 0
    document = json.loads(capsys.readouterr().out)
    assert any("unknown region" in hint for hint in document["runs"][0]["hints"])


@pytest.mark.parametrize(
    "words", [[], ["list"], ["list", "London"], ["show", "gbr/13"], ["set", "gbr/13"]]
)
@pytest.mark.parametrize("json_output", [False, True])
def test_region_commands(store, words, json_output, capsys):
    configure(region="GBR/13")
    assert main(["region", *words, *(["--json"] if json_output else [])]) == 0
    output = capsys.readouterr().out
    if json_output:
        data = json.loads(output)
        if words and words[0] == "list":
            assert any(n["code"] == "GBR/13" for n in data["regions"])
        else:
            assert data["plan"]["region"]["code"] == "GBR/13"
    else:
        assert "London" in output
    if words and words[0] == "set":
        assert settings.load().get("energy.region") == "GBR/13"


def test_region_unset_clear_and_country(store, capsys):
    assert main(["region", "--json"]) == 0
    assert json.loads(capsys.readouterr().out)["plan"] is None
    configure(country="DEU")
    assert main(["region", "--json"]) == 0
    assert json.loads(capsys.readouterr().out)["plan"]["region"]["code"] == "DEU"
    assert main(["region", "set", "GBR/13"]) == 0
    capsys.readouterr()
    assert main(["region", "set", "", "--json"]) == 0
    assert settings.load().get("energy.region") == ""
    capsys.readouterr()


def test_region_unknown_json_and_agent_guard(store, capsys, monkeypatch):
    assert main(["region", "show", "GBX", "--json"]) == 2
    assert "close matches" in capsys.readouterr().out
    monkeypatch.setenv("TT_AGENT", "1")
    assert main(["region", "set", "GBR/13"]) == 8
    assert "--yes" in capsys.readouterr().err
    assert main(["region", "set", "GBR/13", "--yes"]) == 0
    capsys.readouterr()


def test_energy_option_overrides_region_and_no_price_network(store, capsys, monkeypatch):
    monkeypatch.setattr(
        grid,
        "get_day",
        lambda *a, **kw: {
            "intervals": [[0, 1800, {"Wind": 1}, 20, "forecast"]],
            "fetched_at": 0,
            "complete": False,
        },
    )
    configure(region="GBR/13", country="DEU", live=True)
    run = reader(store)
    assert main(["energy", run.id, "--json"]) == 0
    data = json.loads(capsys.readouterr().out)["runs"][0]
    assert data["grid"]["region"]["code"] == "GBR/13"
    assert data["grid"]["live"]["enabled"] is True
    assert main(["energy", run.id, "--region", "WLD", "--json"]) == 0
    data = json.loads(capsys.readouterr().out)["runs"][0]
    assert data["grid"]["region"]["code"] == "WLD"
    assert data["grid"]["settings_from"] == "option"
    assert main(["energy", run.id, "--country", "FRA", "--json"]) == 0
    assert json.loads(capsys.readouterr().out)["runs"][0]["grid"]["region"]["code"] == "FRA"


def test_text_grid_show_and_compare(store, capsys):
    configure(region="GBR/13")
    run = reader(store)
    assert main(["energy", run.id]) == 0
    output = capsys.readouterr().out
    assert "London has no yearly figures of its own" in output
    assert "fossil" in output and "CC BY 4.0" in output
    assert main(["show", run.id]) == 0
    output = capsys.readouterr().out
    # Inside the energy block, as two labelled lines: the region with the level of its
    # figures, and its three largest sources.
    assert "  region       London (GBR/13); the yearly mix of United Kingdom, 2025" in output
    assert "  sources      Gas 31.3%, Wind 29.4%, Bioenergy 13.9%" in output


@pytest.fixture
def fake_capture(monkeypatch):
    import training_tracker.sdk.run as sdk

    monkeypatch.setattr(sdk.socket, "gethostname", lambda: "test-host")
    monkeypatch.setattr(
        sdk.prov, "capture", lambda **kwargs: ({"settings": {}, "environment": {}}, None)
    )
    monkeypatch.setattr(
        sdk,
        "Sampler",
        lambda *args, **kwargs: type(
            "Sampler", (), {"start": lambda self, *args: None, "stop": lambda self: None}
        )(),
    )


@pytest.mark.parametrize("code", ["", "GBR/13"])
def test_init_grid_record_and_resume(store, fake_capture, monkeypatch, code):
    from training_tracker.sdk.run import init

    configure(region=code)
    run = init(project="grid-test", argv=[], telemetry_interval=0)
    path = run.paths.grid_json
    assert path.exists() == bool(code)
    before = path.read_bytes() if code else None
    if code:
        document = json.loads(before)
        assert document["schema_version"] == 2
        assert document["settings"]["region"] == code
        assert document["mix"]["provenance"][0]["licence"] == "CC BY 4.0"
        assert isinstance(document["created_at"], (int, float))
    run.finish()
    configure(region="DEU")
    monkeypatch.setenv("TT_RESUME_FROM", run.id)
    resumed = init(project="grid-test", argv=[], telemetry_interval=0)
    assert path.exists() == bool(code)
    if code:
        assert path.read_bytes() == before
        account = energy_account(RunReader(run.paths.root), region="DEU")
        assert account["grid"]["region"]["code"] == code
        assert account["grid"]["settings_from"] == "run"
    resumed.finish()


def test_snapshot_failure_does_not_fail_run(store, fake_capture, monkeypatch, capsys):
    from training_tracker.sdk.run import init

    configure(region="GBR/13")

    def fail(*args):
        raise RuntimeError("made-up failure")

    monkeypatch.setattr(regions, "snapshot", fail)
    run = init(project="grid-test", argv=[], telemetry_interval=0)
    assert not run.paths.grid_json.exists()
    run.finish()
    lines = [
        line for line in capsys.readouterr().err.splitlines() if "could not record grid" in line
    ]
    assert len(lines) == 1


@pytest.mark.parametrize(
    "local,repeat,offset",
    [
        (datetime(2026, 3, 8, 1), False, -5),
        (datetime(2026, 3, 8, 3), False, -4),
        (datetime(2026, 11, 1, 1), False, -4),
        (datetime(2026, 11, 1, 1), True, -5),
        (datetime(2026, 11, 1, 2), False, -5),
    ],
)
def test_eastern_changes(local, repeat, offset):
    assert prices._eastern_offset(local, repeated=repeat) == offset


@pytest.mark.parametrize("zone", ["HUD VL", "N.Y.C."])
def test_nyiso_two_days_and_second_404(monkeypatch, zone):
    calls = []

    def request(url):
        calls.append(url)
        if "20261118" in url:
            raise HTTPError(url, 404, "not published", {}, None)
        return (
            f'"Time Stamp","Name","PTID","LBMP ($/MWHr)"\n"11/17/2026 19:00","{zone}",61757,32.16\n'
        ).encode()

    monkeypatch.setattr(prices, "_request", request)
    result = prices.fetch_day("nyiso:" + zone, date(2026, 11, 18))
    assert len(calls) == 2
    assert calls[0].endswith("20261117damlbmp_zone.csv")
    assert result["intervals"] == [
        (
            datetime(2026, 11, 18, tzinfo=UTC).timestamp(),
            datetime(2026, 11, 18, 1, tzinfo=UTC).timestamp(),
            pytest.approx(0.03216),
            "USD",
        )
    ]
    assert result["licence"] == "Source: NYISO"
    assert not result["complete"]


def test_nyiso_repeated_hour():
    body = (
        b"Time Stamp,Name,PTID,LBMP ($/MWHr)\n"
        b"11/01/2026 01:00,WEST,1,20\n11/01/2026 01:00,WEST,1,30\n"
        b"11/01/2026 02:00,WEST,1,40\n"
    )
    rows, _, _ = prices._nyiso(body, "WEST")
    assert [datetime.fromtimestamp(r[0], UTC).hour for r in rows] == [5, 6, 7]
    assert [r[2] for r in rows] == [0.02, 0.03, 0.04]


@pytest.mark.parametrize(
    "document,match",
    [
        ({"schema_version": 1, "countries": {"XXX": {}}}, "XXX"),
        ({"schema_version": 1, "countries": {"DEU": {"unknown": True}}}, "unknown"),
        (
            {
                "schema_version": 1,
                "countries": {"DEU": {"zones": [{"code": "bad/zone", "name": "Example"}]}},
            },
            "bad/zone",
        ),
        (
            {
                "schema_version": 1,
                "countries": {
                    "DEU": {"zones": [{"code": "A", "name": "Example", "unexpected": 0}]}
                },
            },
            "unexpected",
        ),
        (
            {
                "schema_version": 1,
                "countries": {
                    "DEU": {
                        "zones": [
                            {"code": "A", "name": "Example"},
                            {"code": "A", "name": "Duplicate"},
                        ]
                    }
                },
            },
            "duplicate",
        ),
        ({"schema_version": 1, "countries": {}, "other": 1}, "other"),
    ],
)
def test_invalid_catalogue(tmp_path, monkeypatch, document, match):
    path = tmp_path / "catalogue"
    path.mkdir()
    (path / "regions.json").write_text(json.dumps(document), encoding="utf-8")

    class Files:
        def joinpath(self, *parts):
            return path / "regions.json"

    regions.load.cache_clear()
    with monkeypatch.context() as patch:
        patch.setattr(regions.resources, "files", lambda *args: Files())
        try:
            with pytest.raises(ValueError, match=match):
                regions.load()
        finally:
            regions.load.cache_clear()


def test_optional_grid_export_import_and_seal(store, tmp_path):
    from training_tracker.store.bundle import export_run, import_run
    from training_tracker.store.lineage import verify
    from training_tracker.store.trash import seal, seal_differences

    run = reader(store)
    document = regions.snapshot({"region": "GBR/13", "live": False}, 100)
    run.paths.grid_json.write_text(json.dumps(document), encoding="utf-8")
    before = seal(run.paths.root)
    assert "grid.json" in before["records"]
    exported = export_run(run, tmp_path)
    imported = import_run(exported, home=tmp_path / "imported")
    assert json.loads(imported.paths.grid_json.read_text(encoding="utf-8")) == document
    assert verify(imported)["ok"] is True
    run.paths.grid_json.write_text("{}", encoding="utf-8")
    assert any("grid.json" in line for line in seal_differences(before, seal(run.paths.root)))


def test_init_country_and_write_failure(store, fake_capture, monkeypatch, capsys):
    import training_tracker.sdk.run as sdk

    configure(country="DEU")
    original = sdk.atomic_write_json

    def write(path, value):
        if path.name == "grid.json":
            raise OSError("fake disk refusal")
        original(path, value)

    monkeypatch.setattr(sdk, "atomic_write_json", write)
    run = sdk.init(project="grid-test", argv=[])
    assert not run.paths.grid_json.exists()
    run.finish()
    assert capsys.readouterr().err.count("could not record grid") == 1
    monkeypatch.setattr(sdk, "atomic_write_json", original)
    run = sdk.init(project="grid-test", argv=[])
    assert json.loads(run.paths.grid_json.read_text(encoding="utf-8"))["region"]["code"] == "DEU"
    run.finish()


def test_run_region_with_intensity_option(store, capsys):
    run = reader(store)
    run.paths.grid_json.write_text(
        json.dumps(regions.snapshot({"region": "GBR/13"}, 10)), encoding="utf-8"
    )
    configure(region="DEU")
    assert main(["energy", run.id, "--intensity", "100", "--json"]) == 0
    entry = json.loads(capsys.readouterr().out)["runs"][0]
    assert entry["grid"]["region"]["code"] == "GBR/13"
    assert entry["grid"]["settings_from"] == "option"
    assert entry["carbon_intensity_g_co2e_per_kwh"] == 100


def test_a_run_recorded_elsewhere_says_whose_region_it_was_given(store, capsys):
    """A run pulled from another machine gets this machine's region, and the account says so."""
    configure(region="DEU")
    run = reader(store)

    def hinted(*options):
        assert main(["energy", run.id, *options, "--json"]) == 0
        hints = json.loads(capsys.readouterr().out)["runs"][0]["hints"]
        return any("recorded on another machine" in hint for hint in hints)

    assert not hinted()
    run.paths.launch_json.write_text(
        json.dumps({"imported": True, "pulled_from": "colab://example/content/tt_home"}),
        encoding="utf-8",
    )
    assert hinted()
    # A region named for this call, or recorded by the run where it ran, is nobody's guess.
    assert not hinted("--region", "USA")
    run.paths.grid_json.write_text(
        json.dumps(regions.snapshot({"region": "GBR/13"}, 10)), encoding="utf-8"
    )
    assert not hinted()


def test_manual_price_does_not_fetch_region_price(store, capsys):
    configure(region="DEU/DE-LU")
    run = reader(store)
    assert main(["energy", run.id, "--price", "0.2", "--json"]) == 0
    entry = json.loads(capsys.readouterr().out)["runs"][0]
    assert entry["live_price"] is None
    assert entry["cost"] == pytest.approx(entry["gpu_energy_kwh"] * 0.2)


def test_zero_share_missing_intensity_does_not_erase_total():
    result = grid.breakdown(
        2,
        {
            "sources": [
                {"source": "Wind", "share": 1, "g_co2e_per_kwh": 10},
                {"source": "Nuclear", "share": 0, "g_co2e_per_kwh": None},
            ]
        },
    )
    assert result["g_co2e"] == 20
    assert result["by_source"][1]["g_co2e"] is None


def test_compare_warns_about_different_recorded_regions(store, capsys):
    first = reader(store)
    second = _write_run(
        store,
        "20261118-110000-abcd",
        [{"t": t, "m": {"gpu/power_w": 100}} for t in range(0, 11, 2)],
    )
    for run, code in ((first, "DEU"), (second, "GBR/13")):
        run.paths.grid_json.write_text(
            json.dumps(regions.snapshot({"region": code}, 1)), encoding="utf-8"
        )
    assert main(["compare", first.id, second.id]) == 0
    assert "different regions" in capsys.readouterr().out


def test_unknown_region_option_is_a_usage_error(store, capsys):
    run = reader(store)
    assert main(["energy", run.id, "--region", "GBX", "--json"]) == 2
    assert "close matches" in capsys.readouterr().out


def test_malformed_optional_grid_is_ignored(store):
    run = reader(store)
    run.paths.grid_json.write_text('{"schema_version": 1, "settings": []}', encoding="utf-8")
    assert energy_account(run, region="DEU")["grid"]["settings_from"] == "configuration"


def test_region_option_keeps_entered_intensity(store, capsys):
    configure(region="GBR/13", g_co2e_per_kwh=123)
    run = reader(store)
    assert main(["energy", run.id, "--region", "DEU", "--json"]) == 0
    entry = json.loads(capsys.readouterr().out)["runs"][0]
    assert entry["grid"]["region"]["code"] == "DEU"
    assert entry["carbon_intensity_g_co2e_per_kwh"] == 123


def test_the_price_command_uses_the_price_zone_of_the_region_in_force(store, monkeypatch, capsys):
    from training_tracker.store import prices

    configure(region="DEU/DE-LU")
    asked = []

    def day(source, day, **kwargs):
        asked.append(source)
        start = 1_800_000_000.0
        return {
            "intervals": [[start, start + 86400, 0.1, "EUR"]],
            "fetched_at": start,
            "provider": "stand-in",
            "kind": "wholesale",
            "licence": "none",
            "complete": True,
        }

    monkeypatch.setattr(prices, "get_day", day)
    assert main(["price", "--json"]) == 0
    document = json.loads(capsys.readouterr().out)
    assert asked == ["energy-charts:DE-LU"]
    assert document["from_region"] == "DEU/DE-LU"
    assert main(["price"]) == 0
    assert "price zone of the region in force (DEU/DE-LU)" in capsys.readouterr().out
    # A region with no price zone still gets the guidance, and nothing is asked for.
    configure(region="GBR/13")
    asked.clear()
    assert main(["price"]) == 0
    assert "No price source is set" in capsys.readouterr().out and asked == []


@pytest.mark.parametrize("version", [1, 2])
def test_recorded_price_terms_and_old_grid_reader(store, version):
    from training_tracker.store.prices import PROVIDERS

    run = _write_run(store, "terms", [])
    document = regions.snapshot({"region": "DEU/DE-LU"}, 100)
    assert document["schema_version"] == 2
    terms = document["price"]["provenance"][0].pop("terms")
    assert terms == PROVIDERS["energy-charts"]["terms"]
    if version == 2:
        document["price"]["provenance"][0]["terms"] = terms
    document["schema_version"] = version
    run.paths.grid_json.write_text(json.dumps(document), encoding="utf-8")
    account = energy_account(run)
    assert account["grid"]["settings_from"] == "run"
    assert account["grid"]["region"]["code"] == "DEU/DE-LU"
