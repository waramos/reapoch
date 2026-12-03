"""Backend evidence and timing must survive resumes without blended comparisons."""

from __future__ import annotations

import pytest

import training_tracker as tt
from training_tracker._util import atomic_write_json, new_run_id
from training_tracker.report.page import build_html
from training_tracker.report.text import build_markdown
from training_tracker.store import JsonlWriter, RunReader
from training_tracker.store.compare import (
    _backend_cautions,
    backend_label,
    compare,
    summarize,
    timing_breakdown,
)
from training_tracker.store.layout import RunPaths


def backend(name, **extra):
    return {"backend": name, "framework": "torch test", "device_name": f"test-{name}", **extra}


def make_reader(tmp_path, name="sample", provenance=None):
    paths = RunPaths(tmp_path / new_run_id())
    paths.ensure()
    atomic_write_json(paths.run_json, {"id": paths.run_id, "name": name, "project": "demo"})
    atomic_write_json(paths.status_json, {"state": "finished"})
    atomic_write_json(paths.provenance_json, provenance or {})
    return RunReader(paths.root)


def write_timing(reader, session, t, total, mean_total=0.5, n=2, **extra):
    record = {
        "step": 1,
        "t": t,
        "total": total,
        "data": total / 4,
        "phases": {"compute": total / 2},
        "other": total / 4,
        "synced": True,
        "mean_total": mean_total,
        "n": n,
        **extra,
    }
    if session is not None:
        record["session"] = session
    JsonlWriter(reader.paths.timing).write(record)


def mixed_reader(tmp_path, legacy=False):
    cpu, gpu = backend("cpu"), backend("rocm")
    provenance = {"backend": gpu, "backend_history": [{**cpu, "until": 20}]}
    if not legacy:
        provenance["backend_sessions"] = [
            {"session": 0, "backend": cpu},
            {"session": 1, "backend": gpu},
        ]
    reader = make_reader(tmp_path, provenance=provenance)
    first, second = (None, None) if legacy else (0, 1)
    write_timing(reader, first, 10, 1, mean_total=0.2, n=2)
    write_timing(reader, first, 11, 1, mean_total=0.8, n=6)
    write_timing(reader, second, 21, 3, mean_total=1, n=2)
    write_timing(reader, second, 22, 3, mean_total=2, n=6)
    return reader


@pytest.mark.parametrize("legacy", [False, True])
def test_timing_uses_only_current_backend_and_weights_unprofiled_steps(tmp_path, legacy):
    result = timing_breakdown(mixed_reader(tmp_path, legacy))
    assert result["total"] == 3
    assert result["profiled_steps"] == 2
    assert result["step_time_unprofiled"] == 1.75
    assert result["unprofiled_steps"] == 8
    assert result["mixed_backends"] is True
    first, second = result["segments"]
    assert [s["backend"] for s in result["segments"]] == ["cpu", "rocm"]
    assert first["total"] == 1 and second["total"] == 3
    assert first["profiled_steps"] == second["profiled_steps"] == 2
    assert first["step_time_unprofiled"] == pytest.approx(0.65)
    assert first["unprofiled_steps"] == 8
    assert second["step_time_unprofiled"] == 1.75
    assert first["sessions"] == ([] if legacy else [0])
    assert second["sessions"] == ([] if legacy else [1])


def test_sessions_do_not_depend_on_record_timestamps(tmp_path):
    reader = mixed_reader(tmp_path)
    write_timing(reader, 0, 1000, 1)
    result = timing_breakdown(reader)
    assert result["total"] == 3
    assert result["segments"][0]["profiled_steps"] == 3


def test_consecutive_sessions_merge_but_a_return_to_a_backend_stays_separate(tmp_path):
    cpu, gpu = backend("cpu"), backend("rocm")
    reader = make_reader(
        tmp_path,
        provenance={
            "backend": cpu,
            "backend_sessions": [
                {"session": i, "backend": b} for i, b in enumerate([cpu, cpu, gpu, cpu])
            ],
        },
    )
    for i, total in enumerate([1, 1, 3, 5]):
        write_timing(reader, i, i, total)
    result = timing_breakdown(reader)
    assert [s["sessions"] for s in result["segments"]] == [[0, 1], [2], [3]]
    assert result["total"] == pytest.approx(7 / 3)
    assert result["profiled_steps"] == 3


def test_framework_changes_split_segments_even_on_the_same_backend(tmp_path):
    old, new = backend("cpu"), backend("cpu", framework="torch next")
    reader = make_reader(
        tmp_path,
        provenance={
            "backend": new,
            "backend_history": [{**old, "until": 20}],
        },
    )
    write_timing(reader, None, 10, 1)
    write_timing(reader, None, 20, 3)
    result = timing_breakdown(reader)
    assert result["total"] == 3
    assert [s["framework"] for s in result["segments"]] == ["torch test", "torch next"]


def test_no_timing_is_empty_and_warmup_only_has_no_profiled_mean(tmp_path):
    reader = make_reader(tmp_path)
    assert timing_breakdown(reader) == {}
    write_timing(reader, None, 1, 999, n=0, warmup=True)
    result = timing_breakdown(reader)
    assert result["profiled_steps"] == 0 and result["total"] is None
    assert result["step_time_unprofiled"] is None and result["unprofiled_steps"] == 0
    assert result["synced"] is False
    assert "999000" not in build_markdown([reader], "test")
    assert build_html([reader], "test")


@pytest.mark.parametrize(
    ("provenance", "expected"),
    [
        ({}, "unverified"),
        ({"backend": backend("cpu")}, "reported"),
        ({"backend": backend("cpu", capabilities={"fp32": True})}, "reported"),
        (
            {
                "backend": backend(
                    "cpu", device="cpu", capabilities={"fp32": True, "device_checked": "cpu"}
                )
            },
            "confirmed",
        ),
        (
            {
                "backend": backend(
                    "cuda", device="cuda:1", capabilities={"fp32": True, "device_checked": "cuda:0"}
                )
            },
            "reported",
        ),
        ({"backend": backend("cpu", capabilities={"fp32": False})}, "failed"),
        # A probe process that crashed records an error but no fp32 flag: no verdict.
        ({"backend": backend("cpu", capabilities={"errors": {"fp32": "crashed"}})}, "reported"),
        ({"backend": backend("cpu", fallback_from="rocm")}, "fallback"),
        (
            {
                "backend": backend("cpu", fallback_from="rocm"),
                "backend_history": [{**backend("rocm"), "until": 20}],
            },
            "mixed",
        ),
    ],
)
def test_backend_status_requires_device_execution_evidence(tmp_path, provenance, expected):
    assert summarize(make_reader(tmp_path, provenance=provenance))["backend_status"] == expected


def test_failed_device_check_is_labelled_and_cautioned(tmp_path):
    provenance = {"backend": backend("rocm", capabilities={"fp32": False})}
    summary = summarize(make_reader(tmp_path, provenance=provenance))
    assert backend_label(summary) == "rocm (failed its device check)"
    cautions = _backend_cautions([summary])
    assert [c["kind"] for c in cautions] == ["failed"]
    assert "failed its device check" in cautions[0]["text"]


def test_unregistered_session_does_not_inherit_previous_confirmation(tmp_path):
    reader = make_reader(
        tmp_path,
        provenance={
            "backend": backend(
                "cpu", device="cpu", capabilities={"fp32": True, "device_checked": "cpu"}
            ),
            "backend_sessions": [{"session": 1, "backend": None, "requested": "rocm"}],
        },
    )
    summary = summarize(reader)
    assert summary["backend_status"] == "unverified"
    assert summary["backend"] is None and summary["backend_requested"] == "rocm"


def test_uninstrumented_run_keeps_the_launch_request(tmp_path):
    reader = make_reader(tmp_path)
    atomic_write_json(reader.paths.run_json, {"instrumented": False})
    atomic_write_json(reader.paths.launch_json, {"backend": "rocm"})
    summary = summarize(reader)
    assert summary["backend_status"] == "unverified" and summary["backend_requested"] == "rocm"
    for report in (build_markdown([reader], "test"), build_html([reader], "test")):
        # In the run table the column says it briefly; the caution says why.
        assert "not verified" in report
        assert "Backend not verified: the script never reported which device" in report
        assert "requested: rocm" in report


def test_comparison_cautions_identify_unverified_mixed_and_fallback_runs(tmp_path):
    unknown = make_reader(tmp_path, "unknown")
    mixed = mixed_reader(tmp_path)
    fallback = make_reader(tmp_path, "fallback", {"backend": backend("cpu", fallback_from="rocm")})
    cautions = compare([unknown, mixed, fallback])["cautions"]
    assert [(c["run"], c["section"], c["kind"]) for c in cautions] == [
        (unknown.id, "backend", "unverified"),
        (mixed.id, "backend", "mixed"),
        (fallback.id, "backend", "fallback"),
    ]
    assert all(set(c) == {"run", "section", "kind", "text"} for c in cautions)


def test_reports_show_segment_rows_and_never_a_blended_timing(tmp_path):
    reader = mixed_reader(tmp_path)
    markdown = build_markdown([reader], "test")
    rows = [line for line in markdown.splitlines() if line.startswith("| ") and "segment " in line]
    assert len(rows) == 2
    assert "/ cpu /" in rows[0] and "| 1000 |" in rows[0] and "| 650 |" in rows[0]
    assert "/ rocm /" in rows[1] and "| 3000 |" in rows[1] and "| 1750 |" in rows[1]
    html = build_html([reader], "test")
    assert "/ cpu /" in html and "/ rocm /" in html
    assert "<td>1000</td>" in html and "<td>3000</td>" in html
    assert "<td>2000</td>" not in html
    assert "Unprofiled wall time" in html and "unprofiled wall time" in markdown


def test_cli_timings_use_one_row_per_segment(tmp_path, capsys):
    from training_tracker.launcher.cli import _print_timings

    _print_timings([mixed_reader(tmp_path)])
    out = capsys.readouterr().out
    header = next(line for line in out.splitlines() if line.startswith("phase"))
    # One column per backend the run was on, in time order, never a blended column.
    assert header.split()[1:] == [h for h in header.split()[1:] if h.endswith(("/cpu", "/rocm"))]
    assert header.index("/cpu") < header.index("/rocm")


def test_session_counter_is_persisted_before_timing_and_increments_on_resume(store, monkeypatch):
    run = tt.init(project="demo", argv=[], timing_every=1)
    run.register_backend(backend("cpu"))
    for _ in run.timed(range(2)):
        pass
    run.finish()
    reader = RunReader(run.dir)
    assert reader.status()["resumes"] == 0
    assert {r["session"] for r in reader.timing()} == {0}
    monkeypatch.setenv("TT_RESUME_FROM", run.id)
    resumed = tt.init(project="demo", argv=[], timing_every=1)
    assert reader.status()["resumes"] == 1
    assert summarize(reader)["backend_status"] == "unverified"
    resumed.register_backend(backend("rocm"))
    for _ in resumed.timed(range(2)):
        pass
    resumed.finish()
    assert {r["session"] for r in reader.timing()} == {0, 1}
    assert [s["backend"] for s in timing_breakdown(reader)["segments"]] == ["cpu", "rocm"]
    third = tt.init(project="demo", argv=[])
    assert third.session == 2 and reader.status()["resumes"] == 2
    third.finish()


def test_server_preserves_timing_envelope_and_exposes_status_and_cautions(store):
    testclient = pytest.importorskip("fastapi.testclient")
    from training_tracker.server.app import create_app

    mixed = mixed_reader(store / "runs")
    unknown = make_reader(store / "runs", "unknown")
    with testclient.TestClient(create_app(), base_url="http://127.0.0.1") as client:
        timing = client.get(f"/api/runs/{mixed.id}/timing").json()
        assert set(timing) == {"records", "breakdown"}
        assert timing["breakdown"] == timing_breakdown(mixed)
        assert timing["records"][0]["session"] == 0
        detail = client.get(f"/api/runs/{mixed.id}").json()
        assert detail["run"]["backend_status"] == "mixed"
        assert detail["timing"] == timing["breakdown"]
        rows = client.get("/api/runs").json()["runs"]
        assert {r["backend_status"] for r in rows} == {"mixed", "unverified"}
        result = client.get("/api/compare", params={"runs": f"{mixed.id},{unknown.id}"}).json()
        assert [c["kind"] for c in result["cautions"]] == ["mixed", "unverified"]
        assert result["timing"][0] == timing["breakdown"]


def test_rows_indexed_by_an_older_summary_are_built_again(store):
    import json

    from training_tracker.server.indexer import Indexer

    reader = make_reader(
        store / "runs", provenance={"backend": backend("rocm", capabilities={"fp32": False})}
    )
    indexer = Indexer(store)
    indexer.poll(full=True)
    assert indexer.row(reader.id)["backend_status"] == "failed"
    # Simulate a row written by code from before the `failed` status.
    stale = {**indexer.row(reader.id), "backend_status": "reported"}
    stale.pop("summary_version")
    indexer._db.execute(
        "UPDATE runs SET signature=?, row_json=? WHERE id=?",
        ("old-signature", json.dumps(stale), reader.id),
    )
    indexer.poll(full=True)
    assert indexer.row(reader.id)["backend_status"] == "failed"


def test_a_readable_gpu_name_is_not_a_hardware_change(tmp_path):
    old = {
        "gpu": "0x1002:0x731f",
        "gpu_driver": "7.0.0-42-generic",
        "cpu": "Ryzen",
        "fingerprint": "same-machine",
    }
    new = {
        "gpu": "Advanced Micro Devices, Inc. [AMD/ATI] Navi 10",
        "gpu_pci_id": "0x1002:0x731f",
        "gpu_driver": "amdgpu (kernel 7.0.0-42-generic)",
        "gpu_driver_fingerprint": "7.0.0-42-generic",
        "cpu": "Ryzen",
        "fingerprint": "same-machine",
    }
    same = compare([make_reader(tmp_path, "a", {"hardware": old}),
                    make_reader(tmp_path, "b", {"hardware": new})])  # fmt: skip
    assert "hardware" not in same["what_changed"]
    rows = {row["key"]: row for row in same["provenance"]["hardware"]}
    assert rows["gpu"]["values"] == [old["gpu"], new["gpu"]]  # still shown as recorded
    assert not rows["gpu"]["differs"] and not rows["gpu_driver"]["differs"]

    other = {**new, "gpu_pci_id": "0x1002:0x73bf", "fingerprint": "other-machine"}
    changed = compare([make_reader(tmp_path, "c", {"hardware": new}),
                       make_reader(tmp_path, "d", {"hardware": other})])  # fmt: skip
    assert "hardware" in changed["what_changed"]
    assert {row["key"]: row for row in changed["provenance"]["hardware"]}["gpu"]["differs"]


def test_time_outside_compute_counts_the_phases_timed_inside_it(tmp_path):
    from training_tracker.store.compare import _timing_figures

    nested = {
        "step": 1,
        "total": 1.0,
        "data": 0.0,
        "phases": {"compute": 0.1, "forward": 0.5, "backward": 0.3},
        "inclusive": {"compute": 0.9},
        "other": 0.1,
        "synced": True,
    }
    plain = {**nested, "step": 2, "phases": {"compute": 0.5}, "other": 0.5}
    del plain["inclusive"]
    assert _timing_figures([nested])["outside_compute"] == pytest.approx(0.1)
    assert _timing_figures([nested])["phases"]["compute"] == pytest.approx(0.1)
    assert _timing_figures([nested, plain])["outside_compute"] == pytest.approx(0.3)
