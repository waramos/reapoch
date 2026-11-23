"""How to rebuild the nuclei U-Net for analysis.

    tt analyze <run> --check                              # which analyses this spec provides for
    tt analyze <run>                                      # every one of them
    tt analyze <run> --what sharpness,attribution,probe

`tt analyze` finds this file by its name, `analysis_spec.py`, in the directory it is run
from or the one the run was started in.

The spec is the segmentation factory with four things of this project's own:

- The validation set holds two kinds of image: fluorescence (bright nuclei on a dark
  background, most of the set) and stained tissue (dark nuclei on a bright background).
  Each image is labelled with its kind, so the probes can say whether the model tells
  the two apart, and the examples are taken from both.
- Patching undoes an inverted contrast, which is roughly what a stained image is to a
  fluorescence one.
- Steering uses the direction from fluorescence towards stained.
- The layers are the U-Net's seven blocks, by name.

The factory chooses the rest: eight example images, twelve others as the background the
SHAP methods compare with, and the number an intervention is judged by, which is the
Dice of each predicted mask against its true mask. `tt analyze <run> --check` prints all of it.
"""

from __future__ import annotations

import torch
from train import KINDS, UNet, image_kinds, segmentation_loss

from training_tracker.analysis import Context, spec
from training_tracker.sdk.datasets import resolve_alias


def inverted_contrast(images: torch.Tensor) -> torch.Tensor:
    return 1.0 - images


def build(request) -> Context:  # noqa: ANN001
    cfg = request.config
    # A run made before the key existed fed the model the image as it is.
    polarity = str(cfg.get("polarity", "as_is"))
    model = UNet(in_channels=3, out_channels=1, base=int(cfg.base), polarity=polarity)

    path = resolve_alias(cfg.data)
    if path.is_dir():
        path = next(iter(sorted(path.glob("*.pt"))))
    payload = torch.load(path, map_location="cpu", weights_only=True)
    images = payload["val_images"].float() / 255.0
    masks = payload["val_masks"].float()

    return spec.segmentation(
        request,
        model,
        images,
        masks,
        loss=segmentation_loss,
        groups=image_kinds(images),
        group_names=KINDS,
        layers=["enc1", "enc2", "enc3", "bottleneck", "dec3", "dec2", "dec1"],
        corrupt=inverted_contrast,
        contrast=(1, 0),  # towards stained, away from fluorescence
        background=12,
        batch_size=16,
    )
