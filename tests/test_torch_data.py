"""Training on a part of the data, a schedule that can be cut, and the Trainer under a budget.

Needs PyTorch. Run with `pixi run -e torch test-torch`.
"""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import pytest
from trainer_support import make_trainer

torch = pytest.importorskip("torch")

import training_tracker as tt  # noqa: E402
from training_tracker.store import RunReader, list_runs  # noqa: E402
from training_tracker.torch.data import (  # noqa: E402
    ShareSampler,
    constant_with_cooldown,
    stratified_subset,
)

EXAMPLE = Path(__file__).resolve().parents[1] / "examples" / "nuclei_unet" / "train.py"


# --- a share of the data each epoch ------


def test_each_epoch_draws_a_fresh_share_and_the_same_one_for_the_same_seed():
    sampler = ShareSampler(100, share=0.25, seed=3)
    first, second = list(sampler), list(sampler)
    assert len(sampler) == len(first) == 25 and len(set(first)) == 25
    assert set(first) != set(second), "another epoch, another part"
    # Over many epochs the whole dataset is seen.
    seen = set(first) | set(second)
    for _ in range(30):
        seen |= set(sampler)
    assert seen == set(range(100))

    # Another sampler with the same seed draws the same epochs: candidates see the same data.
    other = ShareSampler(100, share=0.25, seed=3)
    assert list(other) == first and list(other) == second
    assert list(ShareSampler(100, share=0.25, seed=4)) != first
    # A resumed run names the epoch it is at and goes on with the sequence.
    resumed = ShareSampler(100, share=0.25, seed=3)
    resumed.set_epoch(1)
    assert list(resumed) == second
    assert list(ShareSampler(10, share=1.0)) != list(range(10)) and len(ShareSampler(10, 1.0)) == 10
    assert len(ShareSampler(3, share=0.01)) == 1
    with pytest.raises(ValueError, match="share"):
        ShareSampler(100, share=0)


def test_a_share_works_as_a_loaders_sampler_and_is_written_into_the_run(store):
    run = tt.init(project="p", argv=[])
    data = torch.utils.data.TensorDataset(torch.arange(40).float())
    sampler = ShareSampler(data, share=0.5, seed=1)
    loader = torch.utils.data.DataLoader(data, batch_size=8, sampler=sampler)
    assert len(loader) == 3
    batches = [batch[0] for batch in loader]
    assert sum(len(batch) for batch in batches) == 20
    run.finish()
    assert RunReader(run.dir).provenance()["data_selection"]["train"] == {
        "kind": "share",
        "examples": 20,
        "of": 40,
        "share": 0.5,
        "seed": 1,
    }


def test_a_stratified_subset_keeps_each_label_in_proportion(store):
    labels = torch.tensor([0] * 80 + [1] * 15 + [2] * 5)
    chosen = stratified_subset(labels, share=0.2, seed=0, record=False)
    assert chosen == sorted(set(chosen))
    assert torch.bincount(labels[chosen]).tolist() == [16, 3, 1]
    assert chosen == stratified_subset(labels, 0.2, seed=0, record=False)
    assert chosen != stratified_subset(labels, 0.2, seed=1, record=False)
    # A label with very few examples is never lost.
    assert torch.bincount(labels[stratified_subset(labels, 0.01, record=False)]).tolist() == [
        1,
        1,
        1,
    ]

    run = tt.init(project="p", argv=[])
    stratified_subset(labels.tolist(), share=0.2, seed=0, name="val")
    run.finish()
    recorded = RunReader(run.dir).provenance()["data_selection"]["val"]
    assert recorded["kind"] == "subset" and recorded["examples"] == 20 and recorded["of"] == 100
    assert recorded["stratified"] is True and len(recorded["indices_sha256"]) == 16


def _one_label_at_a_time(labels, share: float, seed: int) -> list[int]:
    values = torch.as_tensor(labels).flatten()
    generator = torch.Generator().manual_seed(seed)
    chosen: list[int] = []
    for label in values.unique(sorted=True):
        members = torch.nonzero(values == label).flatten()
        order = members[torch.randperm(len(members), generator=generator)]
        chosen += order[: max(1, round(len(members) * share))].tolist()
    return sorted(chosen)


def test_a_stratified_subset_is_the_one_each_label_compared_in_turn_gave():
    """Runs compare the digest of the indices, so how the labels are grouped must not change
    which examples are chosen: NaN, which equals no label, and -0.0 beside 0.0 included."""
    many = torch.randint(0, 300, (5000,), generator=torch.Generator().manual_seed(5))
    odd = torch.tensor([float("nan"), -0.0, 0.0, 1.5, float("inf"), 1.5, -0.0] * 30)
    for labels in (many, many.tolist(), odd, odd.reshape(10, 21), [2, 0, 2, 1]):
        for share in (1.0, 0.3, 0.01):
            for seed in (0, 7):
                expected = _one_label_at_a_time(labels, share, seed)
                assert stratified_subset(labels, share, seed, record=False) == expected


# --- a schedule that can be cut ------


def rates(epochs: int, cooldown: float = 0.2) -> list[float]:
    optimizer = torch.optim.SGD([torch.nn.Parameter(torch.zeros(1))], lr=1.0)
    scheduler = constant_with_cooldown(optimizer, epochs, cooldown)
    seen = []
    for _ in range(epochs):
        seen.append(optimizer.param_groups[0]["lr"])
        optimizer.step()
        scheduler.step()
    return seen


def test_the_rate_is_held_and_lowered_only_at_the_end():
    assert rates(10) == pytest.approx([1.0] * 8 + [2 / 3, 1 / 3])
    assert rates(5, cooldown=0.5) == pytest.approx([1, 1, 0.75, 0.5, 0.25])
    assert rates(4, cooldown=0) == [1.0] * 4
    assert rates(1) == pytest.approx([0.5])
    # What a run does before its cooldown does not depend on how long it was going to be.
    assert rates(10)[:6] == rates(40)[:6] == rates(100)[:6]
    with pytest.raises(ValueError):
        constant_with_cooldown(torch.optim.SGD([torch.nn.Parameter(torch.zeros(1))], lr=1), 0)


# --- the Trainer under a budget ------


class Recording(torch.utils.data.Sampler):
    """A sampler that notes which epochs it was told."""

    def __init__(self) -> None:
        self.told: list[int] = []

    def set_epoch(self, epoch: int) -> None:
        self.told.append(epoch)

    def __iter__(self):
        return iter(range(3))

    def __len__(self) -> int:
        return 3


def test_the_trainer_stops_at_its_budget_with_a_checkpoint_and_goes_on_later(store, monkeypatch):
    data = torch.utils.data.TensorDataset(torch.ones(3, 1))
    sampler = Recording()

    class Loader(torch.utils.data.DataLoader):
        def __iter__(self):
            return (batch[0] for batch in super().__iter__())

    loader = Loader(data, batch_size=1, sampler=sampler)
    monkeypatch.setenv("TT_EPOCH_BUDGET", "2")
    run = tt.init(project="p", argv=[])
    trainer = make_trainer(run, checkpoint_every=10)
    result = trainer.fit(loader, epochs=5)
    assert result["epochs"] == 2 and result["stop_requested"] is True
    assert run.checkpoints.latest_step() == 6, "a checkpoint is saved where the budget ends"
    run.finish()
    reader = RunReader(run.dir)
    assert reader.status()["state"] == "stopped" and reader.status()["epochs"] == 2
    assert sampler.told == [0, 1]

    # The next stage: the same run, a larger budget, and the sampler goes on from epoch 2.
    monkeypatch.setenv("TT_RESUME_FROM", run.id)
    monkeypatch.setenv("TT_EPOCH_BUDGET", "4")
    resumed = tt.init(project="p", argv=[])
    again = make_trainer(resumed, checkpoint_every=10)
    assert again.epoch == 2
    assert again.fit(loader, epochs=5)["epochs"] == 4
    resumed.finish()
    assert sampler.told == [0, 1, 2, 3]
    assert RunReader(resumed.dir).status()["epochs"] == 4

    monkeypatch.delenv("TT_EPOCH_BUDGET")
    final = tt.init(project="p", argv=[])
    assert make_trainer(final, checkpoint_every=10).fit(loader, epochs=5)["epochs"] == 5
    final.finish()
    assert RunReader(final.dir).status()["state"] == "finished"


# --- the nuclei example ------


def _example():  # noqa: ANN202
    spec = importlib.util.spec_from_file_location("nuclei_unet_train", EXAMPLE)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def train(monkeypatch, data: Path, *overrides: str) -> RunReader:
    module = _example()
    monkeypatch.setattr(
        sys, "argv", ["train.py", f"data={data}", "base=4", "batch_size=4", *overrides]
    )
    module.main()
    return max(list_runs(), key=lambda reader: reader.status().get("ended_at") or 0)


@pytest.fixture
def tiny(tmp_path, monkeypatch, store) -> Path:
    monkeypatch.setenv("TT_BACKEND", "cpu")
    generator = torch.Generator().manual_seed(0)
    images = torch.randint(0, 256, (20, 3, 32, 32), dtype=torch.uint8, generator=generator)
    masks = (images[:, :1] > 127).to(torch.uint8)
    payload = {
        "train_images": images[:16],
        "train_masks": masks[:16],
        "val_images": images[16:],
        "val_masks": masks[16:],
    }
    torch.save(payload, tmp_path / "tiny.pt")
    return tmp_path / "tiny.pt"


def test_the_example_stops_at_a_budget_and_a_cut_run_matches_a_full_one(tiny, monkeypatch):
    """With the schedule that can be cut, the first epochs of a long run are a short run."""
    options = ("epochs=4", "schedule=constant_cooldown", "cooldown=0.25")
    whole = train(monkeypatch, tiny, *options)
    monkeypatch.setenv("TT_EPOCH_BUDGET", "2")
    part = train(monkeypatch, tiny, *options)
    assert part.status()["state"] == "stopped" and part.status()["epochs"] == 2
    assert whole.status()["epochs"] == 4

    def losses(reader: RunReader) -> list[float]:
        return [value for _, _, value in reader.series()["val/loss"]]

    assert losses(part) == pytest.approx(losses(whole)[:2], rel=1e-6)
    # The rate is held for the first twelve of the sixteen steps and lowered over the last four.
    schedule = _example().learning_rate
    held = [schedule(step, 16, 1e-3, "constant_cooldown", 0.1, 0.25) for step in range(16)]
    assert held[:12] == [1e-3] * 12
    assert held[12:] == pytest.approx([0.8e-3, 0.6e-3, 0.4e-3, 0.2e-3])
    assert schedule(5, 16, 1e-3, "constant_cooldown", 0.1, 0.25) == schedule(
        5, 160, 1e-3, "constant_cooldown", 0.1, 0.25
    )

    # Resumed without a budget, it ends where the uninterrupted run did.
    monkeypatch.delenv("TT_EPOCH_BUDGET")
    monkeypatch.setenv("TT_RESUME_FROM", part.id)
    resumed = train(monkeypatch, tiny, *options)
    assert resumed.id == part.id and resumed.status()["state"] == "finished"
    assert losses(resumed) == pytest.approx(losses(whole), rel=1e-6)


def test_the_example_trains_on_a_share_of_its_data_and_records_it(tiny, monkeypatch):
    run = train(monkeypatch, tiny, "epochs=2", "data_share=0.5")
    assert run.provenance()["data_selection"]["train"] == {
        "kind": "share",
        "examples": 8,
        "of": 16,
        "share": 0.5,
        "seed": 0,
    }
    # Two batches of four an epoch in place of four: four steps in two epochs, not eight.
    # They are numbered from 0, so the last one logged is step 3.
    assert run.status()["last_step"] == 3
    with pytest.raises(ValueError, match="unknown schedule"):
        train(monkeypatch, tiny, "schedule=cosine")
