"""Training on a part of the data, with the choice recorded in the run.

Two ways to make a run cheaper than a pass over all its data, and one schedule that suits
runs that are compared before they end:

- `ShareSampler` draws a fresh random share of the data for every epoch. The model still
  learns from the whole dataset, in shorter epochs, so a search can compare candidates
  earlier than one full pass. The draw depends on the seed and the epoch alone, so every
  candidate of a search sees the same sequence and a resumed run goes on with it.
- `stratified_subset` picks a fixed part once, with each group in proportion. A model tuned
  on a fixed part is tuned for a smaller dataset: the best weight decay and schedule move
  with the amount of data. It is here for quick checks and so that the record is right, not
  as a stand-in for the full data.
- `constant_with_cooldown` holds the learning rate and lowers it only at the very end, so the
  first epochs of a long run are what a short run would have done. A cosine or one-cycle
  schedule is tied to the full length: cut early, it has not been annealed.

Both selections are written to the run (`Run.data_selection`), which is what lets
`tt compare --same data` tell a run on a tenth of a dataset from a run on all of it.
"""

from __future__ import annotations

import hashlib
import math
from collections.abc import Iterator, Sized
from typing import Any

import torch

from ..sdk.run import active_run

__all__ = ["ShareSampler", "constant_with_cooldown", "stratified_subset"]


class ShareSampler(torch.utils.data.Sampler[int]):
    """Each epoch, a fresh random `share` of the dataset's indices, without repeats.

        sampler = ShareSampler(dataset, share=0.25, seed=cfg.seed)
        loader = DataLoader(dataset, batch_size=32, sampler=sampler)

    An epoch is then a quarter of a pass, and four of them see as many examples as one pass,
    though not each example once. The Trainer tells the sampler which epoch it is. A loop of
    its own calls `sampler.set_epoch(epoch)` before each epoch; without that the sampler
    counts its own epochs, which is right until a run is resumed.
    """

    def __init__(self, data_source: Sized | int, share: float, seed: int = 0) -> None:
        if not 0 < share <= 1:
            raise ValueError("share must be above 0 and at most 1")
        self.total = data_source if isinstance(data_source, int) else len(data_source)
        self.share = float(share)
        self.seed = int(seed)
        self.epoch = 0
        self.count = max(1, round(self.total * self.share))
        run = active_run()
        if run is not None:
            run.data_selection(
                "train", "share", self.count, self.total, share=self.share, seed=self.seed
            )

    def set_epoch(self, epoch: int) -> None:
        self.epoch = int(epoch)

    def indices(self, epoch: int) -> list[int]:
        """The indices of one epoch: the same for the same seed and epoch on every machine."""
        generator = torch.Generator().manual_seed(self.seed * 1_000_003 + epoch)
        return torch.randperm(self.total, generator=generator)[: self.count].tolist()

    def __iter__(self) -> Iterator[int]:
        chosen = self.indices(self.epoch)
        self.epoch += 1
        return iter(chosen)

    def __len__(self) -> int:
        return self.count


def stratified_subset(
    labels: Any, share: float, seed: int = 0, name: str = "train", record: bool = True
) -> list[int]:
    """Indices of a fixed part of a dataset, each label in the proportion it has in the whole.

    `labels` is one label for each example (a tensor or a sequence). At least one example of
    every label is kept. The choice depends on the seed alone and is recorded in the active
    run, with a digest of the indices, unless `record` is false.
    """
    if not 0 < share <= 1:
        raise ValueError("share must be above 0 and at most 1")
    values = torch.as_tensor(labels).flatten()
    generator = torch.Generator().manual_seed(int(seed))
    chosen: list[int] = []
    # One sort lists each label's examples in index order, as comparing every example with
    # each label in turn would. It is done on the CPU, where `stable=True` is known to be
    # honoured, whatever device holds the labels. NaN equals no label: it has no members.
    unique, inverse, counts = values.unique(sorted=True, return_inverse=True, return_counts=True)
    groups = torch.sort(inverse.cpu(), stable=True).indices.split(counts.tolist())
    for members, nan in zip(groups, unique.isnan().tolist(), strict=True):
        if nan:
            continue
        order = members[torch.randperm(len(members), generator=generator)]
        chosen += order[: max(1, round(len(members) * share))].tolist()
    chosen.sort()
    run = active_run()
    if record and run is not None:
        digest = hashlib.sha256(",".join(map(str, chosen)).encode()).hexdigest()[:16]
        run.data_selection(
            name,
            "subset",
            len(chosen),
            len(values),
            share=float(share),
            seed=int(seed),
            stratified=True,
            indices_sha256=digest,
        )
    return chosen


def constant_with_cooldown(
    optimizer: torch.optim.Optimizer, epochs: int, cooldown: float = 0.2
) -> torch.optim.lr_scheduler.LambdaLR:
    """The learning rate held, then lowered in a straight line over the last epochs.

    For a scheduler stepped once an epoch, as the Trainer does. `cooldown` is the share of
    the epochs spent lowering, at least one epoch; the last epoch trains at the smallest rate
    above zero. Until the cooldown starts the rate does not depend on `epochs`, so a run
    that is stopped before then trained exactly as a shorter one would have.
    """
    if epochs < 1 or not 0 <= cooldown <= 1:
        raise ValueError("epochs must be at least 1 and cooldown between 0 and 1")
    falling = min(epochs, max(1, math.ceil(epochs * cooldown))) if cooldown > 0 else 0
    start = epochs - falling

    def factor(epoch: int) -> float:
        if epoch < start or not falling:
            return 1.0
        return max(0.0, (epochs - epoch) / (falling + 1))

    return torch.optim.lr_scheduler.LambdaLR(optimizer, factor)
