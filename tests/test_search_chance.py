"""The stated chance that seeds alone carry a difference past the threshold."""

from __future__ import annotations

import math

import pytest

from training_tracker.store import search


def _tail_beyond_two(freedom: int) -> float:
    """Two-sided tail of Student's t beyond 2, by direct integration of its density."""
    scale = math.gamma((freedom + 1) / 2) / (math.sqrt(freedom * math.pi) * math.gamma(freedom / 2))
    steps, top = 200_000, 400.0
    width = (top - 2.0) / steps
    area = 0.0
    for index in range(steps):
        x = 2.0 + (index + 0.5) * width
        area += (1 + x * x / freedom) ** (-(freedom + 1) / 2)
    return 2 * scale * area * width


@pytest.mark.parametrize("runs", [3, 4, 5, 8, 10])
def test_the_table_matches_students_t(runs):
    assert search.chance_by_seeds_alone(runs) == pytest.approx(
        _tail_beyond_two(runs - 1), abs=0.004
    )


def test_three_seeds_are_one_case_in_five_not_one_in_twenty():
    assert round(1 / search.chance_by_seeds_alone(3)) == 5
    assert search.chance_by_seeds_alone(1) is None
    # Many seeds approach the normal curve's one in twenty-two, from above.
    assert 0.0455 < search.chance_by_seeds_alone(200) < 0.05
    assert search.chance_by_seeds_alone(11) < search.chance_by_seeds_alone(10)
