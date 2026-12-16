"""M-PHATE and the activation history it reads, on small histories with known structure."""

from __future__ import annotations

import copy
import json
import math
import zipfile

import pytest

torch = pytest.importorskip("torch")

from trainer_support import make_trainer  # noqa: E402

import training_tracker as tt  # noqa: E402
from training_tracker.analysis import Context, Sink, Skip  # noqa: E402
from training_tracker.analysis.activations import (  # noqa: E402
    ActivationRecorder,
    read_history,
    spread,
)
from training_tracker.analysis.m_phate import (  # noqa: E402
    _diffusion_time,
    _kernel,
    _standardise,
    embed,
    m_phate,
)
from training_tracker.analysis.runner import ANALYSES, ORDER  # noqa: E402
from training_tracker.store.analysis import load_result  # noqa: E402
from training_tracker.store.bundle import export_run  # noqa: E402
from training_tracker.store.reader import RunReader  # noqa: E402


@pytest.fixture
def store(tmp_path, monkeypatch):
    monkeypatch.setenv("TT_HOME", str(tmp_path / "tt"))
    monkeypatch.chdir(tmp_path)
    return tmp_path


def rotating_groups() -> torch.Tensor:
    """Eight times, six units, 32 samples: two groups of three units that start alike and drift
    apart, one turning each way."""
    x = torch.linspace(-math.pi, math.pi, 32)
    return torch.stack(
        [
            torch.stack(
                [
                    torch.sin(x + sign * time * 0.18 + offset)
                    for sign in (-1, 1)
                    for offset in (-0.01, 0.0, 0.01)
                ]
            )
            for time in range(8)
        ]
    )


def record_rotating_groups(root) -> Context:
    """A linear layer whose rows are set to the history, probed with the identity."""
    model = torch.nn.Sequential(torch.nn.Linear(32, 6, bias=False))
    recorder = ActivationRecorder(root, model, ["0"], torch.eye(32))
    for time, values in enumerate(rotating_groups()):
        with torch.no_grad():
            model[0].weight.copy_(values)
        recorder.record(time * 10)
    return Context(model, "cpu")


# --- the method --------------------------------------------------------------------------------


def test_the_kernel_joins_units_within_a_time_and_a_unit_with_itself_across_times() -> None:
    values = torch.tensor(
        [[[1.0, 3.0], [4.0, 4.0]], [[3.0, 1.0], [4.0, 4.0]], [[1.0, 3.0], [4.0, 4.0]]]
    )
    standard = _standardise(values)
    assert torch.equal(standard[0], torch.tensor([[-1.0, 1.0], [0.0, 0.0]]))
    kernel = _kernel(standard, k=2, alpha=5.0, kappa=25)
    assert torch.allclose(kernel, kernel.T) and torch.equal(kernel.diag(), torch.ones(6))
    # Node `time * units + unit`: unit 0 at time 0 and unit 1 at time 1 share nothing.
    assert kernel[0, 3] == 0
    # Within time 0 the two units are one bandwidth apart.
    assert float(kernel[0, 1]) == pytest.approx(math.exp(-1.0))
    # Across times unit 0 moves by sqrt(8) between times 0 and 1 and is back at time 2; unit 1
    # never moves. The fixed width is the mean distance to the farthest time, which is sqrt(8)
    # for unit 0 at each of the three times and 0 for unit 1.
    width = 3 * math.sqrt(8) / 6
    assert float(kernel[0, 2]) == pytest.approx(math.exp(-8 / width**2))
    assert float(kernel[0, 4]) == pytest.approx(1.0)


def test_the_diffusion_time_is_one_when_the_entropy_has_no_knee() -> None:
    assert _diffusion_time(torch.eye(4)) == 1
    assert _diffusion_time(torch.ones(4, 4)) == 1
    # Units that never respond differently give a picture without NaN in it.
    points, _ = embed(torch.ones(3, 2, 4))
    assert torch.isfinite(points).all()


def test_the_picture_keeps_groups_apart_and_a_unit_near_its_earlier_self() -> None:
    points, steps = embed(rotating_groups())
    again, same_steps = embed(rotating_groups())
    assert torch.equal(points, again) and steps == same_steps
    assert points.shape == (48, 2)
    distances = torch.cdist(points, points)
    last = points[-6:]
    assert torch.cdist(last[:3], last[:3]).mean() < torch.cdist(last[:3], last[3:]).mean()
    one_step_on = torch.stack([distances[node, node + 6] for node in range(42)]).mean()
    assert one_step_on < distances.mean()
    with pytest.raises(ValueError, match="times, units, samples"):
        embed(torch.ones(1, 4, 4))


# --- recording ---------------------------------------------------------------------------------


def test_spread_takes_evenly_spaced_indices_with_both_ends() -> None:
    assert spread(5, 8) == [0, 1, 2, 3, 4]
    assert spread(8, 4) == [0, 2, 5, 7]
    assert spread(100, 3) == [0, 50, 99]
    assert spread(4, 1) == [0] and spread(4, 0) == []


def test_the_recorder_saves_small_files_and_leaves_the_model_as_it_was(tmp_path) -> None:
    model = torch.nn.Sequential(torch.nn.Conv2d(1, 8, 1, bias=False), torch.nn.ReLU())
    model[1].eval()
    with torch.no_grad():
        model[0].weight.copy_(torch.arange(8.0).reshape(8, 1, 1, 1))
    inputs = torch.arange(20.0).reshape(5, 1, 2, 2)
    recorder = ActivationRecorder(tmp_path, model, ["0"], inputs, max_samples=3, max_units=4)
    inputs.zero_()  # the recorder keeps its own copy of the probe
    path = recorder.record(10)
    directory, records = read_history(tmp_path)
    assert path == directory / "step-000000010.pt" and len(records) == 1
    stored = torch.load(path, weights_only=True)["0"]
    assert stored.shape == (3, 4) and stored.dtype == torch.float16
    # A channel is one unit, averaged over positions: mean of the image times the weight.
    means = torch.arange(12.0).reshape(3, 4).mean(dim=1)
    assert torch.equal(stored, (means[:, None] * torch.tensor([0.0, 2.0, 5.0, 7.0])).half())
    assert records[0]["widths"] == {"0": 8} and records[0]["samples"] == 3
    assert model.training and model[0].training and not model[1].training
    assert all(not module._forward_hooks for module in model.modules())
    assert path.stat().st_size < 4096


def test_a_step_recorded_again_replaces_the_earlier_one_and_nothing_is_rewritten(tmp_path) -> None:
    model = torch.nn.Linear(4, 3, bias=False)
    probe = torch.eye(4)
    recorder = ActivationRecorder(tmp_path, model, [""], probe)
    recorder.record(10)
    index = tmp_path / "artifacts" / "activations" / "index.jsonl"
    first_line = index.read_text(encoding="utf-8")
    with torch.no_grad():
        model.weight.zero_()
    recorder.record(10)
    resumed = ActivationRecorder(tmp_path, model, [""], probe.clone())
    resumed.record(20)
    directory, records = read_history(tmp_path)
    assert [record["step"] for record in records] == [10, 20]
    assert (
        torch.count_nonzero(torch.load(directory / records[0]["file"], weights_only=True)[""]) == 0
    )
    text = index.read_text(encoding="utf-8")
    assert text.startswith(first_line) and len(text.splitlines()) == 3
    assert sorted(path.name for path in directory.iterdir()) == [
        "index.jsonl",
        "step-000000010.pt",
        "step-000000020.pt",
    ]


def test_recording_builds_no_graph_and_leaves_gradients_as_they_were(tmp_path) -> None:
    seen = []

    class Watched(torch.nn.Linear):
        def forward(self, x):
            seen.append(torch.is_grad_enabled())
            return super().forward(x)

    model = torch.nn.Sequential(Watched(4, 3))
    recorder = ActivationRecorder(tmp_path, model, ["0"], torch.ones(2, 4))
    with torch.enable_grad():
        recorder.record(1)
        assert torch.is_grad_enabled()
    assert seen == [False]


def test_a_resumed_run_must_bring_the_same_probe_layers_and_limits(tmp_path) -> None:
    model = torch.nn.Sequential(torch.nn.Linear(4, 6), torch.nn.Linear(6, 3))
    probe = torch.eye(4)
    ActivationRecorder(tmp_path, model, ["0"], probe).record(1)
    with pytest.raises(ValueError, match="another probe"):
        ActivationRecorder(tmp_path, model, ["0"], probe + 1)
    with pytest.raises(ValueError, match="another layers"):
        ActivationRecorder(tmp_path, model, ["1"], probe)
    with pytest.raises(ValueError, match="another max_units"):
        ActivationRecorder(tmp_path, model, ["0"], probe, max_units=2)
    wider = torch.nn.Sequential(torch.nn.Linear(4, 7), torch.nn.Linear(7, 3))
    with pytest.raises(ValueError, match="another widths"):
        ActivationRecorder(tmp_path, wider, ["0"], probe).record(2)
    for bad in ({"layers": []}, {"layers": ["0", "0"]}, {"inputs": torch.ones(1, 4)}):
        arguments = {"layers": ["0"], "inputs": probe, **bad}
        with pytest.raises(ValueError):
            ActivationRecorder(tmp_path / "other", model, **arguments)
    with pytest.raises(KeyError, match="no layer named"):
        ActivationRecorder(tmp_path / "other", model, ["0", "missing"], probe)
    assert not (tmp_path / "other").exists()


def test_values_too_large_for_half_precision_are_stored_finite(tmp_path) -> None:
    model = torch.nn.Linear(2, 2, bias=False)
    with torch.no_grad():
        model.weight.copy_(torch.tensor([[1e9, 0.0], [0.0, float("nan")]]))
    path = ActivationRecorder(tmp_path, model, [""], torch.eye(2)).record(0)
    stored = torch.load(path, weights_only=True)[""]
    assert torch.isfinite(stored).all() and float(stored.max()) > 60000


def test_a_record_that_points_outside_the_directory_is_ignored(tmp_path) -> None:
    model = torch.nn.Linear(4, 3)
    ActivationRecorder(tmp_path, model, [""], torch.eye(4)).record(1)
    index = tmp_path / "artifacts" / "activations" / "index.jsonl"
    record = json.loads(index.read_text(encoding="utf-8"))
    lines = [
        {**record, "step": 2, "file": "../../elsewhere.pt"},
        {**record, "step": 3, "file": "sub/step.pt"},
        {**record, "step": 4, "schema": 99},
        {**record, "step": "5"},
        {**record, "step": 6, "file": "gone.pt"},
    ]
    with index.open("a", encoding="utf-8", newline="\n") as handle:
        handle.writelines(json.dumps(line) + "\n" for line in lines)
    assert [entry["step"] for entry in read_history(tmp_path)[1]] == [1]


def test_the_trainer_records_at_the_end_of_every_epoch(store) -> None:
    run = tt.init(project="p", argv=[])
    trainer = make_trainer(run)
    recorder = ActivationRecorder(run, trainer.model, [""], torch.ones(4, 1))
    run.add_callback(recorder)
    trainer.fit([torch.ones(2, 1)] * 3, epochs=4)
    run.finish()
    directory, records = read_history(run.dir)
    assert [record["step"] for record in records] == [3, 6, 9, 12]
    values = [
        float(torch.load(directory / r["file"], weights_only=True)[""][0, 0]) for r in records
    ]
    assert values == sorted(values, reverse=True) and len(set(values)) == 4


def test_a_bundle_leaves_activations_out_unless_checkpoints_are_included(tmp_path) -> None:
    run = tmp_path / "run"
    ActivationRecorder(run, torch.nn.Linear(4, 3), [""], torch.eye(4)).record(10)
    (run / "run.json").write_text('{"id": "run"}', encoding="utf-8")
    for include in (False, True):
        target = export_run(
            RunReader(run), tmp_path / f"export-{include}.zip", include_checkpoints=include
        )
        with zipfile.ZipFile(target) as archive:
            names = [name.split("/", 1)[1] for name in archive.namelist()]
        assert ("artifacts/activations/index.jsonl" in names) is include
        assert ("artifacts/activations/step-000000010.pt" in names) is include


# --- the analysis ------------------------------------------------------------------------------


def test_the_analysis_reads_the_recorded_history_within_its_limits(tmp_path) -> None:
    ctx = record_rotating_groups(tmp_path)
    data = m_phate(Sink(tmp_path, step=70), ctx, max_nodes=12, max_timepoints=4, t=2)
    assert data["steps"] == [0, 20, 50, 70] and data["available_timepoints"] == 8
    assert len(data["units"]) == 3 and len(data["points"]) == 12
    assert data["source"] == "recorded activations" and data["diffusion_time"] == 2
    assert data["widths"] == {"0": 6}
    for colour, names in (("time", 4), ("layer", 1)):
        record = load_result(tmp_path, f"m-phate-{colour}-step70")
        assert record["kind"] == "embedding_2d" and record["data"]["method"] == "m_phate"
        assert record["data"]["points"] == data["points"]
        assert len(record["data"]["labels"]) == 12
        assert len(record["data"]["label_names"]) == names
        assert set(record["data"]["labels"]) == set(range(names))
        assert record["params"]["max_nodes"] == 12
    time = load_result(tmp_path, "m-phate-time-step70")["data"]
    # Rows are grouped by step: three units at the first step, then three at the next.
    assert time["labels"] == [0, 0, 0, 1, 1, 1, 2, 2, 2, 3, 3, 3]
    assert time["label_names"] == ["step 0", "step 20", "step 50", "step 70"]
    assert "m_phate" in ANALYSES and ORDER[-1] == "m_phate"


def test_a_recorded_history_is_labelled_cpu_whatever_backend_was_selected(tmp_path) -> None:
    ctx = record_rotating_groups(tmp_path)
    m_phate(Sink(tmp_path, step=70, backend="cuda"), ctx, max_nodes=12, max_timepoints=4, t=2)
    for colour in ("time", "layer"):
        assert load_result(tmp_path, f"m-phate-{colour}-step70")["backend"] == "cpu"


def test_the_most_changeable_units_are_the_ones_kept(tmp_path) -> None:
    model = torch.nn.Sequential(torch.nn.Linear(8, 5, bias=False))
    recorder = ActivationRecorder(tmp_path, model, ["0"], torch.eye(8))
    generator = torch.Generator().manual_seed(0)
    start = torch.randn(5, 8, generator=generator)
    for time in range(4):
        with torch.no_grad():
            weight = start.clone()
            weight[1] += time * torch.randn(8, generator=generator)
            weight[3] += 3 * time * torch.randn(8, generator=generator)
            model[0].weight.copy_(weight)
        recorder.record(time)
    data = m_phate(Sink(tmp_path), Context(model, "cpu"), max_nodes=8)
    assert data["units"] == [["0", 1], ["0", 3]]


def test_without_a_history_the_checkpoints_are_used_and_the_model_is_restored(tmp_path) -> None:
    model = torch.nn.Sequential(torch.nn.Linear(32, 6, bias=False), torch.nn.Identity())
    model[1].eval()
    original = copy.deepcopy(model.state_dict())
    trajectory = [(step, {"0.weight": values}) for step, values in enumerate(rotating_groups())]
    ctx = Context(model, "cpu", inputs=torch.eye(32), layers=["0"], trajectory=trajectory)
    data = m_phate(Sink(tmp_path), ctx, max_timepoints=3)
    assert data["source"] == "checkpoints" and data["steps"] == [0, 4, 7]
    assert len(data["points"]) == 18
    assert torch.equal(model[0].weight, original["0.weight"])
    assert model.training and not model[1].training
    assert all(not module._forward_hooks for module in model.modules())


def test_a_checkpoint_that_is_the_model_s_own_state_dict_is_read_as_it_was() -> None:
    # `model.state_dict()` hands out the model's live tensors, which loading the checkpoints
    # before it overwrites.
    history = rotating_groups()
    model = torch.nn.Sequential(torch.nn.Linear(32, 6, bias=False))
    with torch.no_grad():
        model[0].weight.copy_(history[-1])
    earlier = [(step, {"0.weight": values}) for step, values in enumerate(history[:-1])]

    def picture(last: dict) -> dict:
        trajectory = [*earlier, (7, last)]
        ctx = Context(model, "cpu", inputs=torch.eye(32), layers=["0"], trajectory=trajectory)
        return m_phate(None, ctx, max_timepoints=3)

    copied = picture({"0.weight": history[-1].clone()})
    live = picture(model.state_dict())
    assert live["steps"] == copied["steps"] == [0, 4, 7]
    assert live["points"] == copied["points"]
    assert torch.equal(model[0].weight, history[-1])


def test_records_made_with_another_limit_are_left_out_of_the_history(tmp_path) -> None:
    ctx = record_rotating_groups(tmp_path)
    index = tmp_path / "artifacts" / "activations" / "index.jsonl"
    records = [json.loads(line) for line in index.read_text().splitlines()]

    def rewrite(odd: int) -> None:
        lines = [
            json.dumps({**record, "max_units": 2} if number < odd else record)
            for number, record in enumerate(records)
        ]
        index.write_text("\n".join(lines) + "\n")

    # An index put together from two recordings: the first three were thinned otherwise.
    rewrite(3)
    data = m_phate(Sink(tmp_path, step=70), ctx, max_nodes=12, max_timepoints=4, t=2)
    assert data["available_timepoints"] == 5 and data["steps"][0] == 30
    # Two records that can be compared are not a history, however many the index holds.
    rewrite(6)
    with pytest.raises(Skip, match="three or more"):
        m_phate(Sink(tmp_path, step=70), ctx, max_nodes=12, max_timepoints=4, t=2)


def test_the_analysis_is_skipped_without_three_points_in_training(tmp_path) -> None:
    ctx = Context(torch.nn.Linear(2, 2), "cpu")
    with pytest.raises(Skip, match="three or more points in training"):
        m_phate(Sink(tmp_path), ctx)
    ctx.trajectory = [(step, {}) for step in range(3)]
    with pytest.raises(Skip, match="inputs and layers"):
        m_phate(Sink(tmp_path), ctx)
    recorder = ActivationRecorder(tmp_path, ctx.model, [""], torch.ones(4, 2))
    recorder.record(1)
    recorder.record(2)
    with pytest.raises(Skip, match="three or more"):
        m_phate(Sink(tmp_path), ctx)
    for option in ({"max_nodes": 2}, {"max_timepoints": 2}):
        with pytest.raises(ValueError, match="at least"):
            m_phate(Sink(tmp_path), ctx, **option)


def test_units_of_a_thinned_recording_keep_their_own_numbers(tmp_path) -> None:
    model = torch.nn.Sequential(torch.nn.Linear(8, 8, bias=False))
    recorder = ActivationRecorder(tmp_path, model, ["0"], torch.eye(8), max_units=4)
    generator = torch.Generator().manual_seed(0)
    start = torch.randn(8, 8, generator=generator)
    for time in range(4):
        with torch.no_grad():
            weight = start.clone()
            weight[5] += time * torch.randn(8, generator=generator)
            weight[7] += 3 * time * torch.randn(8, generator=generator)
            model[0].weight.copy_(weight)
        recorder.record(time)
    # Units 0, 2, 5 and 7 were stored, as columns 0 to 3.
    stored = torch.load(tmp_path / "artifacts" / "activations" / "step-000000000.pt")
    assert stored["0"].shape[1] == 4
    data = m_phate(Sink(tmp_path), Context(model, "cpu"), max_nodes=8)
    assert data["units"] == [["0", 5], ["0", 7]]
    assert data["widths"] == {"0": 8}


def test_the_recorder_does_not_write_into_a_run_that_replaced_its_own(tmp_path) -> None:
    import os

    from training_tracker.analysis import RunMoved

    root = tmp_path / "run"
    root.mkdir()
    model = torch.nn.Sequential(torch.nn.Linear(4, 3, bias=False))
    recorder = ActivationRecorder(root, model, ["0"], torch.eye(4))
    recorder.record(1)
    os.rename(root, tmp_path / "moved")
    root.mkdir()
    with pytest.raises(RunMoved):
        recorder.record(2)
    assert list(root.iterdir()) == []
    # A run that is training is written to as before.
    live = type(
        "Run", (), {"dir": tmp_path / "moved", "_closed": False, "_is_owner": lambda self: True}
    )()
    ActivationRecorder(live, model, ["0"], torch.eye(4)).record(2)


@pytest.mark.parametrize("change", ["no probe", "null probe", "no widths"])
def test_records_that_do_not_say_how_they_were_made_are_no_history(tmp_path, change) -> None:
    ctx = record_rotating_groups(tmp_path)
    index = tmp_path / "artifacts" / "activations" / "index.jsonl"
    records = [json.loads(line) for line in index.read_text().splitlines()]
    for record in records:
        if change == "null probe":
            record["probe"] = None
        else:
            del record["probe" if change == "no probe" else "widths"]
    index.write_text("\n".join(json.dumps(record) for record in records) + "\n")
    # Nothing says these were recorded from one batch, or what their columns hold.
    with pytest.raises(Skip, match="three or more"):
        m_phate(Sink(tmp_path, step=70), ctx, max_nodes=12, max_timepoints=4, t=2)


def test_a_model_with_no_weights_runs_where_its_buffers_are(monkeypatch) -> None:
    from types import SimpleNamespace

    from training_tracker.analysis import activations

    class Held(torch.nn.Module):
        def parameters(self, recurse=True):
            return iter(())

        def buffers(self, recurse=True):
            return iter([SimpleNamespace(device="xpu:0")])

    assert activations.model_device(Held()) == "xpu:0"
    assert activations.model_device(torch.nn.ReLU(), "cpu") == "cpu"
    sent = []

    def to_device(batch, device):
        sent.append(device)
        return batch

    monkeypatch.setattr(activations, "to_device", to_device)
    monkeypatch.setattr(activations, "model_device", lambda model, otherwise=None: "xpu:0")
    model = torch.nn.Sequential(torch.nn.ReLU())
    activations.layer_activations(model, ["0"], torch.ones(2, 3))
    assert sent == ["xpu:0"]


def test_a_record_that_describes_nothing_is_no_recording() -> None:
    from training_tracker.analysis.activations import _described

    whole = {"probe": "abc", "layers": ["0"], "widths": {"0": 4}, "max_units": 4}
    assert _described(whole)
    for field, empty in (("layers", []), ("widths", {}), ("max_units", 0)):
        assert not _described({**whole, field: empty}), field
