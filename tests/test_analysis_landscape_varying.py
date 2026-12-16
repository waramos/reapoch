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


class Alternating:
    """Two batches that change places each time the loader is read, as a shuffling one may."""

    def __init__(self) -> None:
        self.reads = 0
        self.batches = [
            (torch.zeros(2, 1), torch.zeros(2, 1)),
            (torch.zeros(2, 1), torch.full((2, 1), 10.0)),
        ]

    def __iter__(self):
        self.reads += 1
        return iter(self.batches if self.reads % 2 else self.batches[::-1])


def test_every_point_is_measured_on_the_same_batches():
    model = torch.nn.Linear(1, 1)
    with torch.no_grad():
        for parameter in model.parameters():
            parameter.zero_()

    def loss_fn(model, batch):
        x, y = batch
        return ((model(x) - y) ** 2).mean()

    base = {name: value.detach().clone() for name, value in model.named_parameters()}
    still = {name: torch.zeros_like(value) for name, value in base.items()}
    # The weights are the same at all four points, so the losses must be too.
    losses, _ = landscape._evaluate_points(
        model, loss_fn, Alternating(), "cpu", [base, still], [(1.0, x) for x in range(4)], 1
    )
    assert len(set(losses)) == 1


def test_a_quotient_that_stands_still_between_two_eigenvalues_is_not_called_converged():
    from training_tracker.analysis import sharpness

    class Saddle(torch.nn.Module):
        """Loss (a^2 - b^2) / 2: the Hessian's eigenvalues are 1 and -1."""

        def __init__(self) -> None:
            super().__init__()
            self.w = torch.nn.Parameter(torch.zeros(2))

        def forward(self) -> torch.Tensor:
            return (self.w[0] ** 2 - self.w[1] ** 2) / 2

    result = sharpness.top_eigenvalue(
        Saddle(), lambda model, batch: model(), [torch.zeros(1)], "cpu", iterations=30
    )
    assert abs(abs(result["top_eigenvalue"]) - 1.0) > 0.01, "the start vector was an eigenvector"
    assert result["converged"] is False
