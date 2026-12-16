"""`tt analyses RUN NAME`: a result in words, whoever wrote the result."""

from __future__ import annotations

import pytest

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


@pytest.mark.parametrize("data", [[1, 2], {"summary": "Flat.", "blocks": 5}])
def test_data_or_blocks_of_the_wrong_shape_leave_the_rest_to_print(store, capsys, data):
    run = tt.init(project="p", argv=[])
    run.finish()
    save_result(run.dir, "sharpness", "sharpness-step2", data)
    assert main(["analyses", "latest", "sharpness"]) == 0
    lines = capsys.readouterr().out.splitlines()
    assert lines[0] == "sharpness-step2  (sharpness-step2, step None)"
    assert lines[1:] == ([] if isinstance(data, list) else ["  Flat."])


def test_tiles_rows_and_columns_of_the_wrong_shape_leave_the_rest_to_print(store, capsys):
    run = tt.init(project="p", argv=[])
    run.finish()
    rows = [["enc1"], ["enc2", 0.5, 9], 7, "enc3"]  # short, long, a number, text
    report = {
        "blocks": [
            {"type": "tiles", "items": 3},
            {"type": "tiles", "items": [{"label": "trace", "value": 2.5}]},
            {"type": "table", "columns": ["Layer", "Rise"], "rows": rows},
            {"type": "table", "columns": [1, None], "rows": [[2, 3]]},
            {"type": "table", "columns": 7, "rows": [[1]]},
        ],
    }
    save_result(run.dir, "sharpness", "sharpness-step2", report)
    assert main(["analyses", "latest", "sharpness"]) == 0
    lines = [line.rstrip() for line in capsys.readouterr().out.splitlines()]
    assert lines[1:] == [
        "  trace = 2.5",
        # A short row is padded, a long one cut, and what is not a row is left out.
        "  Layer  Rise",
        "  -----  ----",
        "  enc1   -",
        "  enc2   0.5",
        "  1  None",
        "  -  ----",
        "  2  3",
        # Columns that are not a list are none: an empty table, as one without columns.
        "",
        "",
        "",
    ]
