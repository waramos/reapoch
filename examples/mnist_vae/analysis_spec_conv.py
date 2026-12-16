"""How to rebuild the convolutional MNIST VAE (`train_conv.py`) for analysis.

    tt analyze <run> --spec analysis_spec_conv.py --check
    tt analyze <run> --spec analysis_spec_conv.py

Same role as `analysis_spec.py`, for the convolutional model. The model uses
the posterior mean for every reconstruction, so the analyses see no sampling
noise, as in the MLP spec.
"""

from __future__ import annotations

import struct

import torch
from train_conv import ConvVAE, conv_loss

from training_tracker.analysis import Context
from training_tracker.sdk.datasets import resolve_alias


class AnalysisConvVAE(ConvVAE):
    """The same weights and layers, with a deterministic reconstruction."""

    def posterior(self, x):  # noqa: ANN001, ANN202
        x = x.view(-1, 1, 28, 28)
        hidden = self.encoder(x)
        return self.mu(hidden), self.log_var(hidden)

    def decode_logits(self, z):  # noqa: ANN001, ANN202
        d = self.fc(z).view(-1, 2 * self.channels, 7, 7)
        return self.decoder(d).view(-1, 784)

    def forward(self, x):  # noqa: ANN001, ANN202
        mu, log_var = self.posterior(x)
        return self.decode_logits(mu), mu, log_var


def read_idx_images(path) -> torch.Tensor:  # noqa: ANN001
    data = path.read_bytes()
    magic, count, rows, cols = struct.unpack(">IIII", data[:16])
    if magic != 2051:
        raise ValueError(f"{path} is not an IDX image file")
    images = torch.frombuffer(bytearray(data[16:]), dtype=torch.uint8)
    return images.view(count, 1, rows, cols).float() / 255.0


def read_idx_labels(path) -> torch.Tensor:  # noqa: ANN001
    data = path.read_bytes()
    magic, _count = struct.unpack(">II", data[:8])
    if magic != 2049:
        raise ValueError(f"{path} is not an IDX label file")
    return torch.frombuffer(bytearray(data[8:]), dtype=torch.uint8).long()


def build(request) -> Context:  # noqa: ANN001
    cfg = request.config
    model = AnalysisConvVAE(cfg.latent_dim, cfg.channels, cfg.hidden)
    if request.state is not None:
        model.load_state_dict(request.state["model"])
    model.to(request.device).eval()

    root = resolve_alias(cfg.data) / "MNIST" / "raw"
    images = read_idx_images(root / "t10k-images-idx3-ubyte")[:2048]
    labels = read_idx_labels(root / "t10k-labels-idx1-ubyte")[:2048]
    batches = [(images[i : i + 512],) for i in range(0, len(images), 512)]
    labelled = [(images[i : i + 512], labels[i : i + 512]) for i in range(0, len(images), 512)]

    def loss_fn(model, batch):  # noqa: ANN001, ANN202
        (x,) = batch
        mu, log_var = model.posterior(x)
        loss, _, _ = conv_loss(model.decode_logits(mu), x, mu, log_var, cfg.beta, cfg)
        return loss

    with torch.no_grad():
        mu, log_var = model.posterior(images[:512].to(request.device))
        kl = (0.5 * (mu.pow(2) + log_var.exp() - 1 - log_var)).mean(dim=0)
    top_dimension = int(kl.argmax())
    examples = images[:8]
    corrupted = examples.clone()
    corrupted[:, :, 10:18, :] = 0

    def render(values):  # noqa: ANN001, ANN202
        if isinstance(values, tuple):
            return torch.sigmoid(values[0]).reshape(-1, 28, 28)
        return values.reshape(-1, 28, 28)

    return Context(
        model=model,
        device=request.device,
        loss_fn=loss_fn,
        loader=batches,
        forward=lambda x: model.posterior(x)[0],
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
        posterior=model.posterior,
        decode=lambda z: torch.sigmoid(model.decode_logits(z)),
        extra={
            "image_shape": (28, 28),
            "class_names": [f"latent {i}" for i in range(cfg.latent_dim)],
        },
    )
