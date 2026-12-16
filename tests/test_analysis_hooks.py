"""The helpers that read and change activations: a record must be what the layer produced."""

from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")

from training_tracker.analysis import hooks, units  # noqa: E402


def _model(inplace: bool):
    """An identity layer followed by a ReLU, with and without the in-place form."""
    linear = torch.nn.Linear(2, 2, bias=False)
    with torch.no_grad():
        linear.weight.copy_(torch.eye(2))
    return torch.nn.Sequential(linear, torch.nn.ReLU(inplace=inplace))


INPUTS = torch.tensor([[-1.0, 2.0], [-3.0, 1.0], [-2.0, 5.0]])


@pytest.mark.parametrize("inplace", [False, True])
@pytest.mark.parametrize("to_cpu", [False, True])
def test_a_detached_record_is_what_the_layer_produced(inplace, to_cpu):
    model = _model(inplace)
    with hooks.capture(model, ["0"], to_cpu=to_cpu) as seen:
        output = model(INPUTS)
    # The record is the layer's own output, not what the next operation made of it.
    assert torch.equal(seen["0"], INPUTS)
    assert torch.equal(output, INPUTS.clamp(min=0))
    assert not seen["0"].requires_grad
    seen["0"].zero_()  # changing the record must not reach the model's tensors
    assert torch.equal(model(INPUTS), INPUTS.clamp(min=0))


@pytest.mark.parametrize("inplace", [False, True])
def test_an_attached_record_gives_the_gradient_at_the_layer(inplace):
    model = _model(inplace)
    with hooks.capture(model, ["0"], detach=False) as seen:
        output = model(INPUTS)
    assert torch.equal(seen["0"].detach(), INPUTS)
    (gradient,) = torch.autograd.grad(output.sum(), seen["0"])
    # d relu(a) / d a: one where the activation is positive, zero elsewhere.
    assert torch.equal(gradient, (INPUTS > 0).float())
    assert torch.equal(output, INPUTS.clamp(min=0))


def test_a_residual_written_in_place_does_not_change_the_record():
    class Block(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.f = torch.nn.Linear(2, 2, bias=False)
            with torch.no_grad():
                self.f.weight.copy_(2 * torch.eye(2))

        def forward(self, x):
            out = self.f(x)
            out += x
            return out

    block = Block()
    with hooks.capture(block, ["f"]) as seen:
        output = block(INPUTS)
    assert torch.equal(seen["f"], 2 * INPUTS)
    assert torch.equal(output, 3 * INPUTS)


def test_dead_units_are_counted_before_an_in_place_relu():
    """The reviewer's case: unit 0 is negative on every example, so the layer output is not dead."""
    model = _model(inplace=True)
    with hooks.capture(model, ["0"]) as seen:
        model(INPUTS)
    activations = hooks.unit_activations(seen["0"])
    assert torch.equal(activations[:, 0], torch.tensor([-1.0, -3.0, -2.0]))


def test_only_the_entries_that_share_the_model_s_memory_are_copied():
    class Odd(torch.nn.Module):
        """A sparse buffer and extra state, which have no dense storage to compare."""

        def __init__(self):
            super().__init__()
            self.linear = torch.nn.Linear(2, 2)
            self.register_buffer("mask", torch.eye(2).to_sparse())

        def get_extra_state(self):
            return {"any": "object"}

        def set_extra_state(self, state):
            pass

    model = Odd()
    live = model.state_dict()
    state = hooks._unshared(model, live)
    for key in ("linear.weight", "linear.bias"):
        assert torch.equal(state[key], live[key])
        assert state[key].untyped_storage().data_ptr() != live[key].untyped_storage().data_ptr()
    assert state["mask"] is live["mask"] and state["_extra_state"] is live["_extra_state"]
    # The module versions load_state_dict reads are kept beside the tensors.
    assert state._metadata is live._metadata
    separate = dict(state)
    assert hooks._unshared(model, separate) is separate


@pytest.mark.parametrize("shift", [-7, -1, 0, 1, 3, 5, 12])
@pytest.mark.parametrize("axis", [-2, -1])
def test_the_slice_built_roll_matches_torch_roll(shift, axis):
    values = torch.arange(2 * 3 * 4 * 5, dtype=torch.float32).reshape(2, 3, 4, 5)
    assert torch.equal(units._rolled(values, shift, axis), torch.roll(values, shift, axis))


def test_recorded_activations_are_reduced_where_they_are_produced(monkeypatch):
    from training_tracker.analysis import activations, hooks

    torch.manual_seed(0)
    model = torch.nn.Sequential(
        torch.nn.Conv2d(1, 3, 3, padding=1), torch.nn.ReLU(), torch.nn.Conv2d(3, 2, 1)
    )
    inputs = torch.rand(10, 1, 8, 8)
    whole = {}
    with hooks.capture(model.eval(), ["0", "2"]) as seen:
        model(inputs)
        whole = {name: hooks.unit_activations(seen[name].float()) for name in seen}

    kept = []
    real = hooks.capture

    def watching(*args, **kwargs):
        context = real(*args, **kwargs)
        record = context.__enter__()
        kept.append(record)

        class Leaving:
            def __enter__(self):
                return record

            def __exit__(self, *error):
                return context.__exit__(*error)

        return Leaving()

    monkeypatch.setattr(activations, "capture", watching)
    values = activations.layer_activations(model, ["0", "2"], inputs)
    # One value per example and unit, the same as reducing the whole output afterwards.
    assert values["0"].shape == (10, 3) and values["2"].shape == (10, 2)
    for name in whole:
        assert torch.allclose(values[name], whole[name], atol=1e-6)
    # What the hooks held was already reduced: no (N, C, H, W) tensor waits for the pass to end.
    assert all(tensor.dim() == 2 for tensor in kept[0].values())
    # The examples go through together: a layer that uses its batch's statistics in eval
    # mode gives what it gives for the whole batch.
    normed = torch.nn.Sequential(
        torch.nn.Linear(2, 2), torch.nn.BatchNorm1d(2, track_running_stats=False)
    ).eval()
    many = torch.cat([torch.rand(64, 2), torch.rand(1, 2) + 5])
    with torch.no_grad():
        together = normed(many)
    assert torch.allclose(activations.layer_activations(normed, ["1"], many)["1"], together)
    with pytest.raises(ValueError, match="reduce needs detach"):
        with hooks.capture(model, ["0"], detach=False, reduce=lambda t: t):
            pass
