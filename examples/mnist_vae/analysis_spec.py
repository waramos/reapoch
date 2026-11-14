"""How to rebuild the MNIST VAE for analysis.

    tt analyze <run> --spec analysis_spec.py
    tt analyze <run> --spec analysis_spec.py --what sharpness,landscape_2d,latent
    tt analyze <run> --spec analysis_spec.py --what top_examples,ablation
    tt analyze <run> --spec analysis_spec.py --what activation_patching,steering,sparse_autoencoder

`tt analyze` loads a checkpoint and calls `build`. A checkpoint holds weights
only, so this file says what the model is, what loss to study, and which data
to use. Every field of the context is optional apart from the model and
device; each analysis runs if the fields it needs are present.

Interventions measure mean reconstructed pixel brightness, not digit accuracy.
Patching restores occluded digits; steering contrasts digit 1 against digit 0.
All reconstructions decode the posterior mean, so latent sampling adds no noise.
"""

from __future__ import annotations

import struct

import torch
from train import VAE, read_idx_images, vae_loss

from training_tracker.analysis import Context
from training_tracker.sdk.datasets import resolve_alias


class AnalysisVAE(VAE):
    """Use the same weights and layers, with a deterministic reconstruction."""

    def forward(self, x):
        hidden = self.encoder(x)
        mu, log_var = self.mu(hidden), self.log_var(hidden)
        return self.decoder(mu), mu, log_var


def read_idx_labels(path) -> torch.Tensor:  # noqa: ANN001
    data = path.read_bytes()
    magic, _count = struct.unpack(">II", data[:8])
    if magic != 2049:
        raise ValueError(f"{path} is not an IDX label file")
    return torch.frombuffer(bytearray(data[8:]), dtype=torch.uint8).long()


def build(request) -> Context:  # noqa: ANN001
    cfg = request.config
    model = AnalysisVAE(cfg.latent_dim, cfg.hidden)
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
    corrupted = examples.clone()
    corrupted[:, :, 10:18, :] = 0

    def render(values):
        if isinstance(values, tuple):
            return torch.sigmoid(values[0]).reshape(-1, 28, 28)
        return values.reshape(-1, 28, 28)

    return Context(
        model=model,
        device=request.device,
        loss_fn=loss_fn,
        loader=batches,
        forward=lambda x: posterior(x)[0],
        inputs=examples,
        targets=torch.full((len(examples),), top_dimension),
        layers=["encoder.2", "mu", "decoder.1"],
        metric=lambda output: torch.sigmoid(output[0]).mean(dim=1),
        clean_inputs=examples,
        corrupted_inputs=corrupted,
        positive_inputs=images[labels == 1][:32],
        negative_inputs=images[labels == 0][:32],
        render=render,
        labelled_loader=labelled,
        posterior=posterior,
        decode=lambda z: torch.sigmoid(model.decoder(z)),
        extra={
            "image_shape": (28, 28),
            "class_names": [f"latent {i}" for i in range(cfg.latent_dim)],
        },
    )
