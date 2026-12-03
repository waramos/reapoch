"""Pre-flight evidence in read commands, using synthetic run files."""

import json

import pytest

from training_tracker.launcher import cli
from training_tracker.store.diagnose import diagnose
from training_tracker.store.reader import RunReader


@pytest.fixture
def record(tmp_path, monkeypatch):
    monkeypatch.setenv("TT_HOME", str(tmp_path))
    monkeypatch.setattr(cli.Path, "home", classmethod(lambda cls: tmp_path / "home"))
    root = tmp_path / "runs" / "sample"
    root.mkdir(parents=True)
    (root / "run.json").write_text(
        json.dumps({"id": "sample", "name": "sample", "created": 1}), encoding="utf-8"
    )
    return root


def write_record(root, status="tight", mode="error", refused=False, failure=None):
    resource = {
        "status": status,
        "needed_low_bytes": 1024**3,
        "needed_high_bytes": 2 * 1024**3,
        "free_bytes": 1536 * 1024**2,
    }
    suggestions = ["A batch size of 2 fits."]
    report = {
        "resources": {"gpu": resource, "disk": {"status": "unknown"}},
        "suggestions": suggestions,
        "mode": mode,
    }
    events = [{"type": "preflight", "report": report}]
    if refused:
        events.append(
            {
                "type": "preflight_refused",
                "resources": {"gpu": resource},
                "suggestions": suggestions,
            }
        )
    events.append(
        {
            "type": "preflight_comparison",
            "estimated_allocator_bytes": 100,
            "measured_peak_bytes": 150,
        }
    )
    (root / "events.jsonl").write_text(
        "".join(json.dumps(event) + "\n" for event in events), encoding="utf-8"
    )
    (root / "status.json").write_text(
        json.dumps(
            {
                "state": "failed",
                "failure": failure or {"type": "PreflightError", "message": "refused"},
            }
        ),
        encoding="utf-8",
    )


@pytest.mark.parametrize("refused", [False, True])
def test_refused_diagnose_has_sourced_resource_and_suggestions(record, refused):
    write_record(record, status="does not fit", refused=refused)
    facts = diagnose(RunReader(record))["completion"]["facts"]
    predicted = next(fact for fact in facts if fact["id"] == "preflight")
    assert predicted["source"] == "events.jsonl"
    assert "1.0 GiB to 2.0 GiB" in predicted["text"] and "1.5 GiB free" in predicted["text"]
    refused = next(fact for fact in facts if fact["id"] == "preflight_refused")
    assert "before the model was moved to the GPU" in refused["text"]
    assert "batch size of 2" in refused["text"]


@pytest.mark.parametrize(
    "status,mode,failure",
    [
        ("tight", "error", {"type": "OutOfMemoryError", "message": "allocation failed"}),
        ("does not fit", "warn", {"type": "RuntimeError", "message": "CUDA out of memory"}),
    ],
)
def test_oom_explains_recorded_preflight(record, status, mode, failure):
    write_record(record, status=status, mode=mode, failure=failure)
    facts = diagnose(RunReader(record))["completion"]["facts"]
    fact = next(fact for fact in facts if fact["id"] == "preflight_oom")
    assert "out-of-memory" in fact["text"]
    assert ("TT_PREFLIGHT=warn" if mode == "warn" else "tight") in fact["text"]
    assert "batch size of 2" in fact["text"]
    assert fact["source"] == "events.jsonl; status.json"


def test_show_summarises_events_and_cuts_at_word(record, capsys):
    message = "complete " * 36 + "remaining"
    write_record(record, refused=True, failure={"type": "PreflightError", "message": message})
    assert cli.main(["show", "sample"]) == 0
    text = capsys.readouterr().out
    lines = text.splitlines()
    assert any("preflight  gpu: tight" in line for line in lines)
    assert any("preflight_refused  stopped before" in line for line in lines)
    assert any("PyTorch's peak 150 bytes against 100 bytes estimated" in line for line in lines)
    assert "{'resources':" not in text
    failure = next(line for line in lines if "failure      " in line)
    assert failure.endswith("complete...")


def test_show_keeps_consecutive_preflight_events_on_separate_lines(record, capsys):
    write_record(record)
    events = (record / "events.jsonl").read_text(encoding="utf-8").splitlines()
    (record / "events.jsonl").write_text("\n".join([events[0], *events]) + "\n", encoding="utf-8")
    assert cli.main(["show", "sample"]) == 0
    assert capsys.readouterr().out.count("preflight  gpu: tight") == 2


def test_show_legacy_comparison(record, capsys):
    write_record(record)
    (record / "events.jsonl").write_text(
        json.dumps(
            {
                "type": "preflight_comparison",
                "estimated_bytes": 100,
                "measured_peak_bytes": 90,
                "measured_to_estimated_ratio": 0.9,
            }
        )
        + "\n",
        encoding="utf-8",
    )
    assert cli.main(["show", "sample"]) == 0
    assert "low estimate predicted 100 bytes; measured 90 bytes" in capsys.readouterr().out


@pytest.mark.parametrize(
    "native,passed,emulated",
    [(False, True, True), (True, True, False), (None, True, False), (False, False, False)],
)
def test_show_native_bfloat16(record, capsys, native, passed, emulated):
    write_record(record)
    (record / "provenance.json").write_text(
        json.dumps(
            {
                "backend": {
                    "backend": "cuda",
                    "capabilities": {"bf16": passed, "bf16_native": native, "fp16": True},
                }
            }
        ),
        encoding="utf-8",
    )
    assert cli.main(["show", "sample"]) == 0
    line = next(line for line in capsys.readouterr().out.splitlines() if "capabilities " in line)
    assert ("bf16 (emulated)" in line) is emulated
    assert "bf16_native" not in line
    assert "fp16=yes" in line


def test_a_word_that_holds_the_letters_oom_is_not_out_of_memory(record):
    failure = {"type": "FileNotFoundError", "message": "no such file: data/bedroom/001.png"}
    write_record(record, status="tight", mode="error", failure=failure)
    facts = diagnose(RunReader(record))["completion"]["facts"]
    assert not [fact for fact in facts if fact["id"] == "preflight_oom"]
    write_record(record, status="tight", mode="error", failure={"type": "X", "message": "OOM."})
    facts = diagnose(RunReader(record))["completion"]["facts"]
    assert [fact for fact in facts if fact["id"] == "preflight_oom"]
