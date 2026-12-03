"""Which entries move between the points of a loss curve or surface."""

from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")

from training_tracker.analysis import landscape  # noqa: E402


def test_an_entry_that_is_zero_at_the_far_end_of_a_line_still_moves():
    start = {"weight": torch.ones(1), "bias": torch.ones(1)}
    end = {"weight": torch.ones(1), "bias": torch.zeros(1)}
    line = [(1.0, 0.0), (0.5, 0.5), (0.0, 1.0)]
    assert set(landscape._varying([start, end], line)) == {"weight", "bias"}


def test_on_a_surface_only_entries_with_a_direction_move():
    base = {"weight": torch.ones(1), "frozen": torch.ones(1)}
    first = {"weight": torch.ones(1), "frozen": torch.zeros(1)}
    second = {"weight": torch.zeros(1), "frozen": torch.zeros(1)}
    surface = [(1.0, x, y) for y in (-1.0, 1.0) for x in (-1.0, 1.0)]
    assert landscape._varying([base, first, second], surface) == ["weight"]
