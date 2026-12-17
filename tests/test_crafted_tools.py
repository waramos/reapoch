"""Crafted runs and the commands that check, trace and explain one: none of them may stop.

Each case is a run brought in by `tt import` from a bundle the test writes, as in
tests/test_crafted_runs.py. `tt validate` reports a file or a line of the wrong shape as a
problem, with its file and line; `tt repro` and its endpoint, `tt trace`, `tt diagnose` and
`tt export` read what they can and show the rest as not recorded.
"""

from __future__ import annotations

import json
import zipfile
from pathlib import Path
from typing import Any

import pytest
from crafted_support import CRAFTED, DEEP, GOOD, HUGE, lines, two_runs

import training_tracker as tt
from training_tracker.launcher import cli
from training_tracker.paths import runs_dir
from training_tracker.store import RunReader, lineage, registry
from training_tracker.store.diagnose import diagnose


def _clean_exit(store: Path, err: str) -> None:
    """No traceback was printed and no crash log was written."""
    assert "unexpected error" not in err and "Traceback" not in err
    assert not (store / "crashes").exists()


# --- tt validate ---------------------------------------------------------------

# A good record of each file `tt validate` checks line by line.
GOOD_RECORDS = {
    "metrics/scalars.jsonl": {"step": 1, "t": 1.0, "m": {"loss": 0.5}},
    "metrics/system.jsonl": {"t": 1.0, "m": {"cpu/util": 5.0}},
    "metrics/timing.jsonl": {"step": 1, "t": 1.0, "total": 0.2},
    "events.jsonl": {"t": 1.0, "type": "run_start"},
}


def _problems(store: Path, capsys: pytest.CaptureFixture[str]) -> list[str]:
    """What `tt validate` reports of the crafted run, which it must call invalid."""
    assert cli.main(["validate", CRAFTED]) == 1
    out, err = capsys.readouterr()
    _clean_exit(store, err)
    head, *problems = out.splitlines()
    assert head == f"{CRAFTED}: {len(problems)} problem(s)"
    return [problem.strip() for problem in problems]


@pytest.mark.parametrize("name", sorted(GOOD_RECORDS))
def test_validate_reports_each_line_that_cannot_be_read_or_is_not_an_object(
    store, tmp_path, capsys, name
):
    records = lines(GOOD_RECORDS[name], DEEP, "null", "7", "[1]", '"x"', "true")
    two_runs(store, tmp_path, {name: records})
    short = Path(name).name
    assert [p for p in _problems(store, capsys) if p.startswith(f"{short}:")] == [
        f"{short}:2: nested more than 100 levels deep",
        *(f"{short}:{number}: not an object" for number in range(3, 8)),
    ]


@pytest.mark.parametrize(
    ("name", "text"),
    [
        ("run.json", "7"),
        ("run.json", '"x"'),
        ("run.json", "[1]"),
        ("status.json", "[1]"),
        ("status.json", "true"),
        ("config.json", "[1]"),
        ("provenance.json", "7"),
    ],
)
def test_validate_reports_a_file_that_is_not_an_object(store, tmp_path, capsys, name, text):
    two_runs(store, tmp_path, {})
    (runs_dir(store) / CRAFTED / name).write_text(text, encoding="utf-8")
    assert f"{name}: not an object" in _problems(store, capsys)


def test_validate_reports_a_run_json_that_cannot_be_read_and_checks_the_files_beside_it(
    store, tmp_path, capsys
):
    """A run whose script never called `tt.init()` has no run.json; one there must be read."""
    two_runs(store, tmp_path, {})
    root = runs_dir(store) / CRAFTED
    (root / "run.json").write_text(DEEP, encoding="utf-8")
    (root / "provenance.json").write_text("7", encoding="utf-8")
    problems = _problems(store, capsys)
    assert "run.json is missing or unreadable" in problems
    assert "provenance.json: not an object" in problems


# --- tt repro and its endpoint ---------------------------------------------------

REPRO_CASES: dict[str, dict[str, Any]] = {
    "code_true": {"provenance.json": {"code": True}},
    "hardware_number": {"provenance.json": {"hardware": 7}},
    "environment_list": {"provenance.json": {"environment": [1]}},
    "backend_text": {"provenance.json": {"backend": "x"}},
    "seed_list": {"provenance.json": {"seed": [1]}},
    "datasets_text": {"provenance.json": {"datasets": "x"}},
    "dataset_null": {"provenance.json": {"datasets": {"digits": None}}},
    "command_text": {"provenance.json": {"command": "x"}},
    # `tt import` moves the command to `recorded_command`.
    "command_too_large": {"launch.json": {"command": HUGE}},
    "checkpoint_hash_too_large": {
        "lineage.jsonl": lines({"type": "checkpoint", "file": "a.pt", "sha256": HUGE})
    },
    "checkpoint_hash_list": {
        "lineage.jsonl": lines({"type": "checkpoint", "file": "a.pt", "sha256": [1]})
    },
}


@pytest.mark.parametrize("case", sorted(REPRO_CASES))
@pytest.mark.parametrize("as_json", [False, True])
def test_repro_reads_what_it_can(store, tmp_path, capsys, monkeypatch, case, as_json):
    two_runs(store, tmp_path, REPRO_CASES[case])
    monkeypatch.chdir(tmp_path)  # git is asked about this directory, not about the checkout
    code = cli.main(["repro", CRAFTED, *(["--json"] if as_json else [])])
    out, err = capsys.readouterr()
    _clean_exit(store, err)
    assert code in (0, 1)  # 1 when something would differ from the original
    if as_json:
        assert json.loads(out)["run_id"] == CRAFTED
    else:
        assert "to run it again:" in out


@pytest.mark.parametrize("case", sorted(REPRO_CASES))
def test_the_repro_endpoint_reads_what_it_can(store, tmp_path, monkeypatch, case):
    """The run page's Repro button asks this; it answered 500."""
    testclient = pytest.importorskip("fastapi.testclient")
    from training_tracker.server.app import create_app

    two_runs(store, tmp_path, REPRO_CASES[case])
    monkeypatch.chdir(tmp_path)
    app = create_app(poll_interval=3600.0)
    with testclient.TestClient(app, base_url="http://127.0.0.1") as client:
        response = client.get(f"/api/runs/{CRAFTED}/repro")
    assert response.status_code == 200
    assert response.json()["run_id"] == CRAFTED


def test_repro_shows_what_is_not_of_its_shape_as_not_recorded(store, tmp_path):
    provenance = {"code": True, "datasets": {"digits": None}, "seed": [1], "command": "x"}
    declared = lines({"type": "checkpoint", "file": "a.pt", "sha256": HUGE})
    two_runs(store, tmp_path, {"provenance.json": provenance, "lineage.jsonl": declared})
    result = lineage.reproduce(RunReader(runs_dir(store) / CRAFTED), cwd=tmp_path)
    checks = {check["name"]: check for check in result["checks"]}
    for name in ("commit", "dataset digits"):
        assert (checks[name]["recorded"], checks[name]["status"]) == (None, "unknown")
    assert checks["checkpoint a.pt"]["status"] == "unknown"
    assert checks["checkpoint a.pt"]["note"] == "no file with this hash is recorded in the store"
    assert result["seed"] is None
    assert result["command"] == ["tt", "run", "--"]


def _registered_model(name: str) -> None:
    """A version 1 of model `name`, from a run of this machine's own."""
    run = tt.init(project="survey", name="base", argv=[])
    run.checkpoints.save({"w": [1]}, step=1)
    run.finish()
    registry.promote(RunReader(run.dir), name)


@pytest.mark.parametrize("version", [[1], {"v": 1}, True], ids=["list", "object", "true"])
def test_a_used_model_whose_version_is_not_a_number_is_not_in_the_registry(
    store, tmp_path, capsys, monkeypatch, version
):
    """The registry holds version 1; a record naming it with a list once stopped the lookup."""
    _registered_model("m")
    declared = lines({"type": "model", "name": "m", "version": version, "sha256": "a" * 64})
    two_runs(store, tmp_path, {"lineage.jsonl": declared})
    reader = RunReader(runs_dir(store) / CRAFTED)
    (parent,) = lineage.parents(reader, store)
    assert (parent["type"], parent["version"], parent["missing"]) == ("model", version, True)
    checks = {check["name"]: check for check in lineage.reproduce(reader, cwd=tmp_path)["checks"]}
    assert checks[f"model m v{version}"]["current"] is None

    monkeypatch.chdir(tmp_path)
    assert cli.main(["trace", CRAFTED]) == 0
    assert "(no longer in the registry)" in capsys.readouterr().out
    assert cli.main(["repro", CRAFTED]) in (0, 1)
    _clean_exit(store, capsys.readouterr().err)

    # The run page's lineage and Repro panels ask the same.
    testclient = pytest.importorskip("fastapi.testclient")
    from training_tracker.server.app import create_app

    with testclient.TestClient(create_app(poll_interval=3600.0), base_url="http://127.0.0.1") as c:
        for url in (f"/api/runs/{CRAFTED}/lineage", f"/api/runs/{CRAFTED}/repro"):
            assert c.get(url).status_code == 200


# --- tt trace ----------------------------------------------------------------------

TRACE_CASES: dict[str, dict[str, Any]] = {
    "commit_too_large": {"provenance.json": {"code": {"commit": HUGE}}},
    "commit_list": {"provenance.json": {"code": {"commit": [1]}}},
    "commit_object": {"provenance.json": {"code": {"commit": {"x": 1}}}},
    "dataset_hash_number": {"provenance.json": {"datasets": {"digits": {"sha256": 7}}}},
    "dataset_hash_object": {"provenance.json": {"datasets": {"digits": {"sha256": {"x": 1}}}}},
    "checkpoint_input_hash_too_large": {
        "lineage.jsonl": lines({"type": "checkpoint", "file": "a.pt", "sha256": HUGE})
    },
    "checkpoint_input_hash_object": {
        "lineage.jsonl": lines({"type": "checkpoint", "file": "a.pt", "sha256": {"x": 1}})
    },
    "artifacts_without_hash_or_kind": {
        "artifacts/manifest.jsonl": lines(
            {"file": "a.txt", "kind": "text", "sha256": None},
            {"file": "b.txt", "kind": [1], "sha256": True},
            {"file": "c.txt"},
        )
    },
    "checkpoint_without_step_or_hash": {
        "checkpoints/manifest.jsonl": lines({"file": "step-1.pt", "t": 1.0}),
        "checkpoints/step-1.pt": "x",
    },
}


@pytest.mark.parametrize("case", sorted(TRACE_CASES))
def test_trace_reads_what_it_can(store, tmp_path, capsys, case):
    two_runs(store, tmp_path, TRACE_CASES[case])
    assert cli.main(["trace", CRAFTED]) == 0
    out, err = capsys.readouterr()
    assert "built from" in out and "produced" in out
    _clean_exit(store, err)


def test_trace_shows_what_is_not_text_as_not_recorded(store, tmp_path, capsys):
    files = {
        **TRACE_CASES["artifacts_without_hash_or_kind"],
        **TRACE_CASES["checkpoint_without_step_or_hash"],
        "provenance.json": {"code": {"commit": HUGE}, "datasets": {"digits": {"sha256": 7}}},
        "lineage.jsonl": lines({"type": "checkpoint", "file": "a.pt", "sha256": HUGE}),
    }
    two_runs(store, tmp_path, files)
    assert cli.main(["trace", CRAFTED]) == 0
    out = capsys.readouterr().out.splitlines()
    assert out[1].endswith("  no commit")
    for line in (
        "  dataset digits: None files, ",
        "  checkpoint a.pt  sha256 ",
        "  checkpoint step -  step-1.pt  ",
        "  artifact text  a.txt  ",
        "  artifact file  b.txt  ",
        "  artifact file  c.txt  ",
    ):
        assert line in out


def test_trace_of_a_run_lists_a_crafted_run_that_used_it(store, tmp_path, capsys):
    """`used by` reads every other run's records, and one crafted run once stopped it."""
    files = {
        "provenance.json": {"code": {"commit": HUGE, "dirty": True}},
        "lineage.jsonl": lines({"type": "run", "run_id": GOOD, "role": "teacher"}),
    }
    two_runs(store, tmp_path, files)
    assert cli.main(["trace", GOOD]) == 0
    out, err = capsys.readouterr()
    (line,) = out.split("used by\n")[1].splitlines()
    assert line.startswith(f"  run {CRAFTED[-9:]} crafted")
    assert line.endswith("  no commit+  (as run)")
    _clean_exit(store, err)


# --- tt diagnose ---------------------------------------------------------------------

DIAGNOSE_CASES: dict[str, list[Any]] = {
    "report_text": [{"type": "preflight", "report": "x"}],
    "resources_null": [{"type": "preflight", "report": {"resources": None}}],
    "resources_list": [{"type": "preflight", "report": {"resources": [1]}}],
    "resource_list": [{"type": "preflight", "report": {"resources": {"gpu": [1]}}}],
    "status_list": [{"type": "preflight", "report": {"resources": {"gpu": {"status": [1]}}}}],
    "sizes_of_other_types": [
        {
            "type": "preflight",
            "report": {
                "resources": {
                    "gpu": {
                        "status": "fits",
                        "needed_low_bytes": "x",
                        "needed_high_bytes": HUGE,
                        "free_bytes": [1],
                    }
                }
            },
        }
    ],
    "resource_keys_of_the_fact": [
        {
            "type": "preflight",
            "report": {"resources": {"gpu": {"status": "fits", "text": "x", "source": "y"}}},
        }
    ],
    "suggestions_too_large": [
        {"type": "preflight", "report": {}},
        {"type": "preflight_refused", "suggestions": HUGE},
    ],
    "suggestions_null": [
        {"type": "preflight", "report": {}},
        {"type": "preflight_refused", "suggestions": None},
    ],
}


@pytest.mark.parametrize("case", sorted(DIAGNOSE_CASES))
@pytest.mark.parametrize("as_json", [False, True])
def test_diagnose_reads_what_it_can_of_preflight_records(store, tmp_path, capsys, case, as_json):
    two_runs(store, tmp_path, {"events.jsonl": lines(*DIAGNOSE_CASES[case])})
    assert cli.main(["diagnose", CRAFTED, *(["--json"] if as_json else [])]) == 0
    out, err = capsys.readouterr()
    if as_json:
        assert json.loads(out)["run"] == CRAFTED
    else:
        assert out.startswith(f"diagnosis of {CRAFTED}")
    _clean_exit(store, err)


def test_diagnose_keeps_its_own_text_and_shows_sizes_that_are_not_numbers_as_unknown(
    store, tmp_path
):
    resource = {"status": "fits", "needed_low_bytes": "x", "needed_high_bytes": HUGE}
    resource.update(free_bytes=[1], id="w", text="x", source="y", resource="z", margin_bytes=1)
    events = lines(
        {"type": "preflight", "report": {"resources": {"cpu": resource}}},
        {"type": "preflight_refused", "suggestions": "x"},
    )
    two_runs(store, tmp_path, {"events.jsonl": events})
    facts = diagnose(RunReader(runs_dir(store) / CRAFTED))["completion"]["facts"]
    (preflight,) = [fact for fact in facts if fact["id"] == "preflight"]
    assert preflight == {
        "id": "preflight",
        "text": "Pre-flight cpu: fits; needed unknown to unknown, unknown free.",
        "source": "events.jsonl",
        "resource": "cpu",
        "status": "fits",
        "needed_low_bytes": "x",
        "needed_high_bytes": HUGE,
        "free_bytes": [1],
        "margin_bytes": 1,
    }
    (refused,) = [fact for fact in facts if fact["id"] == "preflight_refused"]
    assert refused["suggestions"] == []


def test_diagnose_reads_an_out_of_memory_failure_beside_resources_of_other_types(store, tmp_path):
    status = {"state": "failed", "failure": {"type": "RuntimeError", "message": "out of memory"}}
    report = {"mode": "warn", "resources": {"gpu": [1], "cpu": {"status": "tight"}}}
    events = lines({"type": "preflight", "report": {**report, "suggestions": HUGE}})
    two_runs(store, tmp_path, {"status.json": status, "events.jsonl": events})
    facts = diagnose(RunReader(runs_dir(store) / CRAFTED))["completion"]["facts"]
    (oom,) = [fact for fact in facts if fact["id"] == "preflight_oom"]
    assert oom["suggestions"] == []
    assert oom["text"].endswith("was allowed through under TT_PREFLIGHT=warn. ")


# --- tt export ---------------------------------------------------------------------


def test_export_writes_tags_that_read_as_infinity_as_null(store, tmp_path, capsys):
    """Python reads 1e309, and `Infinity` as written here, as infinity; JSON has no such value."""
    two_runs(store, tmp_path, {"run.json": {"tags": [float("inf"), "kept"]}})
    destination = tmp_path / "out.zip"
    assert cli.main(["export", CRAFTED, "-o", str(destination)]) == 0
    _clean_exit(store, capsys.readouterr().err)

    def refuse(token: str) -> None:
        raise AssertionError(f"{token} is not JSON")

    with zipfile.ZipFile(destination) as archive:
        text = archive.read("run/annotations.jsonl").decode("utf-8")
    (record,) = [json.loads(line, parse_constant=refuse) for line in text.splitlines()]
    assert record["tags"] == [None, "kept", "imported"]


# --- tt promote ----------------------------------------------------------------


def test_promote_reads_what_it_can_of_a_crafted_run(store, tmp_path, capsys):
    """The model's lineage records what the run's provenance holds in the shape it belongs in."""
    provenance = {"code": "x", "environment": [1], "backend": 7, "hardware": True, "datasets": "x"}
    files = {
        "provenance.json": provenance,
        "checkpoints/manifest.jsonl": lines({"file": "step-1.pt", "step": 1, "t": 1.0}),
        "checkpoints/step-1.pt": "x",
    }
    two_runs(store, tmp_path, files)
    assert cli.main(["promote", CRAFTED, "--as", "crafted"]) == 0
    _clean_exit(store, capsys.readouterr().err)
    model = registry.get_model("crafted", None)
    assert model["lineage"]["commit"] is None and model["lineage"]["datasets"] == {}


# --- values nested deeper than the readers take ----------------------------------------


def _nested(depth: int) -> str:
    return "[" * depth + "]" * depth


# Written as text: the parser takes these depths, and the code that walks what it read
# recursed (the share filter and the export's scrubber near 1,000 levels, the dashboard's
# serialiser at 255).
NESTED_CASES = {
    "provenance": lambda depth: {"provenance.json": f'{{"code": {{"commit": {_nested(depth)}}}}}'},
    "events": lambda depth: {"events.jsonl": f'{{"t": 1, "type": "x", "x": {_nested(depth)}}}\n'},
    "config": lambda depth: {"config.json": f'{{"b": {_nested(depth)}}}'},
    "scalars": lambda depth: {
        "metrics/scalars.jsonl": lines(
            {"step": 1, "t": 1.0, "m": {"loss": 0.5}},
            f'{{"step": 2, "t": 2.0, "m": {{"loss": 0.25, "x": {_nested(depth)}}}}}',
        )
    },
}


@pytest.mark.parametrize("depth", [300, 5000])
def test_a_point_holding_a_deeply_nested_value_keeps_its_numbers(store, tmp_path, depth):
    """Its readers keep only numbers, so scalars.jsonl is read at any depth."""
    two_runs(store, tmp_path, NESTED_CASES["scalars"](depth))
    points = RunReader(runs_dir(store) / CRAFTED).series()["loss"]
    assert [value for _, _, value in points] == [0.5, 0.25]


@pytest.mark.parametrize("depth", [300, 5000])
@pytest.mark.parametrize("case", sorted(NESTED_CASES))
def test_commands_read_a_run_holding_a_value_nested_too_deeply(
    store, tmp_path, capsys, case, depth
):
    two_runs(store, tmp_path, NESTED_CASES[case](depth))
    for argv in (
        ["export", CRAFTED, "--output", str(tmp_path / "out.zip")],
        ["show", CRAFTED, "--json"],
        ["compare", CRAFTED, GOOD],
        ["report", CRAFTED, "-o", str(tmp_path / "report")],
    ):
        assert cli.main(argv) == 0, argv
        _clean_exit(store, capsys.readouterr().err)


@pytest.mark.parametrize("depth", [300, 5000])
@pytest.mark.parametrize("case", sorted(NESTED_CASES))
def test_the_run_page_reads_a_run_holding_a_value_nested_too_deeply(
    store, tmp_path, monkeypatch, case, depth
):
    """From about 255 levels down, the run request answered 500.

    The lineage and repro requests did too when the value was in the provenance.
    """
    testclient = pytest.importorskip("fastapi.testclient")
    from training_tracker.server.app import create_app

    two_runs(store, tmp_path, NESTED_CASES[case](depth))
    monkeypatch.chdir(tmp_path)
    with testclient.TestClient(create_app(poll_interval=3600.0), base_url="http://127.0.0.1") as c:
        for end in ("", "/lineage", "/repro", "/verify"):
            assert c.get(f"/api/runs/{CRAFTED}{end}").status_code == 200, end
