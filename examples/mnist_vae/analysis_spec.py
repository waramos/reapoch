"""How to rebuild the MNIST VAE for analysis.

    tt analyze <run> --spec analysis_spec.py
    tt analyze <run> --spec analysis_spec.py --what sharpness,landscape_2d,latent

`tt analyze` loads a checkpoint and calls `build`. A checkpoint holds weights
only, so this file says what the model is, what loss to study, and which data
to use. Every field of the context is optional apart from the model and
device; each analysis runs if the fields it needs are present.
"""

from __future__ import annotations

import struct

import torch
from train import VAE, read_idx_images, vae_loss

from training_tracker.analysis import Context
from training_tracker.sdk.datasets import resolve_alias


def read_idx_labels(path) -> torch.Tensor:  # noqa: ANN001
    data = path.read_bytes()
    magic, _count = struct.unpack(">II", data[:8])
    if magic != 2049:
        raise ValueError(f"{path} is not an IDX label file")
    return torch.frombuffer(bytearray(data[8:]), dtype=torch.uint8).long()


def build(request) -> Context:  # noqa: ANN001
    cfg = request.config
    model = VAE(cfg.latent_dim, cfg.hidden)
    if request.state is not None:
        model.load_state_dict(request.state["model"])
    model.to(request.device).eval()

    root = resolve_alias(cfg.data) / "MNIST" / "raw"
    images = read_idx_images(root / "t10k-images-idx3-ubyte")[:2048]
    labels = read_idx_labels(root / "t10k-labels-idx1-ubyte")[:2048]
    batches = [(images[i : i + 512],) for i in range(0, len(images), 512)]
    labelled = [(images[i : i + 512], labels[i : i + 512]) for i in range(0, len(images), 512)]

    def posterior(x):  # noqa: ANN001, ANN202
        hidden = model.encoder(x)
        return model.mu(hidden), model.log_var(hidden)

    def loss_fn(model, batch):  # noqa: ANN001, ANN202
        # The training loss samples the latent, which would make the surface
        # noisy. Decoding the posterior mean gives the same loss without noise.
        (x,) = batch
        mu, log_var = posterior(x)
        loss, _, _ = vae_loss(model.decoder(mu), x, mu, log_var, cfg.beta)
        return loss

    # Attribution asks which pixels drive the most informative latent dimension.
    with torch.no_grad():
        mu, log_var = posterior(images[:512].to(request.device))
        kl = (0.5 * (mu.pow(2) + log_var.exp() - 1 - log_var)).mean(dim=0)
    top_dimension = int(kl.argmax())
    examples = images[:8]

    return Context(
        model=model,
        device=request.device,
        loss_fn=loss_fn,
        loader=batches,
        forward=lambda x: posterior(x)[0],
        inputs=examples,
        targets=torch.full((len(examples),), top_dimension),
        layers=["encoder.2", "mu", "decoder.1"],
        labelled_loader=labelled,
        posterior=posterior,
        decode=lambda z: torch.sigmoid(model.decoder(z)),
        extra={
            "image_shape": (28, 28),
            "class_names": [f"latent {i}" for i in range(cfg.latent_dim)],
        },
    )
