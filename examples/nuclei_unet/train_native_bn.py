"""Run train.py with batch normalisation computed by PyTorch's own kernel.

For a GPU whose vendor library cannot compile its batch-normalisation kernel. On a Radeon
RX 5700 XT with a ROCm 10.1.0 build, batch normalisation on images of 64 by 64 pixels or
more fails with `miopenStatusUnknownError` (docs/environments.md). Convolutions still go
through the vendor library; only batch normalisation leaves it. The result of the layer is
the same, so a run made this way compares with one made by train.py.

    tt run --backend rocm -- python train_native_bn.py seed=0
"""

from __future__ import annotations

import torch
import train
from torch import nn

_vendor_forward = nn.BatchNorm2d.forward


def _native_forward(self: nn.BatchNorm2d, x: torch.Tensor) -> torch.Tensor:
    # PyTorch reaches MIOpen through its cuDNN switch, so turning that off for this one
    # call sends the layer to PyTorch's own kernel and nothing else.
    with torch.backends.cudnn.flags(enabled=False):
        return _vendor_forward(self, x)


if __name__ == "__main__":
    nn.BatchNorm2d.forward = _native_forward
    print("batch normalisation: PyTorch's own kernel, not the vendor library")
    train.main()
