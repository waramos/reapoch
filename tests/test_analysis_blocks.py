"""Validation of the shared report block contract."""

import pytest

# blocks.py is standard library only, but its package imports torch.
pytest.importorskip("torch")

from training_tracker.analysis import blocks  # noqa: E402


@pytest.mark.parametrize(
    "bound", [0, -1, float("nan"), float("inf"), -float("inf"), True, "1", None]
)
def test_bars_reject_invalid_fixed_bounds(bound):
    block = {"type": "bars", "items": [], "max": bound}
    with pytest.raises(ValueError, match="max must be finite and positive"):
        blocks.validate({"blocks": [block]})


@pytest.mark.parametrize("signed", [False, True])
def test_bars_optional_fixed_scale(signed):
    items = [{"label": "unit", "value": -2 if signed else 2}]
    fixed = blocks.bars(items, signed=signed, max=1.0)
    assert fixed["max"] == 1.0
    assert fixed["signed"] is signed
    blocks.validate({"blocks": [fixed]})
    automatic = blocks.bars(items, signed=signed)
    assert "max" not in automatic
    blocks.validate({"blocks": [automatic]})
