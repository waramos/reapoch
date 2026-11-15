"""Framework warnings are evidence for one active run, not all past runs."""

from __future__ import annotations

import warnings

import pytest

pytest.importorskip("torch")

import training_tracker as tt  # noqa: E402
from training_tracker.store import RunReader  # noqa: E402
from training_tracker.torch import _watch_cpu_fallback  # noqa: E402
from training_tracker.torch import capabilities  # noqa: E402


def test_reported_fallback_is_recorded_only_on_the_active_unfinished_run(store, monkeypatch):
    forwarded = []
    monkeypatch.setattr(warnings, "showwarning", lambda *args: forwarded.append(args))
    message = "The operator 'aten::example' will fall back to run on the CPU"
    first = tt.init(project="demo", argv=[])
    _watch_cpu_fallback(first)
    hook = warnings.showwarning
    first.finish()
    second = tt.init(project="demo", argv=[])
    _watch_cpu_fallback(second)
    _watch_cpu_fallback(second)
    assert warnings.showwarning is hook
    warnings.showwarning(message, UserWarning, "train.py", 1)
    assert len(forwarded) == 1
    assert not [e for e in RunReader(first.dir).events() if e["type"] == "op_cpu_fallback"]
    warnings.showwarning(message, UserWarning, "train.py", 1)
    second.finish()
    warnings.showwarning(message, UserWarning, "train.py", 1)
    assert len(forwarded) == 3
    events = [e for e in RunReader(second.dir).events() if e["type"] == "op_cpu_fallback"]
    assert len(events) == 1 and events[0]["op"] == "aten::example"
    third = tt.init(project="demo", argv=[])
    _watch_cpu_fallback(third)
    warnings.showwarning(message, UserWarning, "train.py", 1)
    third.finish()
    assert len(forwarded) == 4
    assert len([e for e in RunReader(third.dir).events() if e["type"] == "op_cpu_fallback"]) == 1


def test_probe_executes_the_selected_device_index_and_records_evidence(monkeypatch):
    import torch
    from training_tracker import backends

    calls = []

    def child(name, only, index):
        calls.append((name, only, index))
        return {"fp32": True}, 0

    monkeypatch.setattr(capabilities, "_run_child", child)
    result = capabilities.probe(backends.get("cuda"), torch.device("cuda:2"))
    assert calls == [("cuda", None, 2)]
    assert result["device_checked"] == "cuda:2"


def test_failed_probe_does_not_claim_device_confirmation(monkeypatch):
    from training_tracker import backends

    monkeypatch.setattr(capabilities, "_run_child", lambda *args: ({"fp32": False}, 0))
    result = capabilities.probe(backends.get("cpu"))
    assert result["device_checked"] is None
