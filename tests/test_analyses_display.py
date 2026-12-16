"""`tt analyses RUN NAME`: a result in words, whoever wrote the result."""

from __future__ import annotations

import training_tracker as tt
from training_tracker.launcher.cli import main
from training_tracker.store.analysis import save_result


def test_entries_that_are_not_objects_are_skipped(store, capsys):
    # A run imported from a bundle holds results that someone else wrote.
    run = tt.init(project="p", argv=[])
    run.finish()
    report = {
        "summary": "The loss is flat here.",
        "blocks": [
            1,
            "tiles",
            None,
            {"type": "tiles", "items": [2, {"label": "trace", "value": 2.5}]},
            {"type": "table", "columns": ["Direction", "Rise"], "rows": [["top", 0.25]]},
        ],
    }
    save_result(run.dir, "sharpness", "sharpness-step2", report)
    assert main(["analyses", "latest", "sharpness"]) == 0
    text = capsys.readouterr().out
    assert "The loss is flat here." in text and "trace = 2.5" in text
    assert "top" in text and "0.25" in text
