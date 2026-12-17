"""What a network has learned: feature extraction, similarity, rank and probe metrics.

Features are read with forward hooks while the model runs in eval mode on the
device, and moved to the CPU at once. Every statistic here is computed on the
CPU (float64 where accuracy matters), so nothing depends on the device
supporting linear algebra or float64.

Metrics are plain functions on `(N, D)` CPU tensors. The `*_report` functions
call them and record the result with a `Sink`; pass `sink=None` to compute and
return the data without writing anything.

References: linear CKA (Kornblith et al. 2019), effective rank (Roy & Vetterli
2007) and RankMe (Garrido et al. 2023), alignment and uniformity (Wang & Isola
2020), weighted kNN evaluation (Wu et al. 2018), active units (Burda et al.
2016).
"""

from __future__ import annotations

import math
from collections.abc import Callable, Iterable, Mapping, Sequence
from typing import Any

import torch

from . import Context, Sink, Skip, call_model, require, timer, to_device
from .hooks import preserved, select_output

__all__ = [
    "ANALYSES",
    "active_units",
    "alignment_uniformity",
    "cka_matrix",
    "cka_report",
    "effective_rank",
    "embedding_report",
    "extract",
    "kl_per_dimension",
    "knn_probe",
    "latent_report",
    "latent_traversal",
    "linear_cka",
    "linear_probe",
    "participation_ratio",
    "pca_2d",
    "probe_report",
    "representation_report",
    "singular_spectrum",
    "split",
    "ssl_report",
]

_COLLAPSE_FRACTION = 0.05  # effective rank below this share of the dimension means collapse


# --- extraction --------------------------------------------------------------


def _inputs_of(batch: Any) -> Any:
    return batch[0] if isinstance(batch, (list, tuple)) else batch


def _pool(output: Any, pool: str) -> torch.Tensor:
    """Reduce a module output to `(N, D)` float32 on the CPU (always a fresh copy)."""
    if isinstance(output, (tuple, list)):
        output = output[0]
    if not isinstance(output, torch.Tensor):
        hint = (
            f" Name an entry with layer:KEY; available keys: {list(output)}."
            if isinstance(output, Mapping)
            else ""
        )
        raise TypeError(f"cannot read features from a module output of type {type(output)}" + hint)
    out = output.detach()
    if out.dim() == 1:
        out = out.unsqueeze(1)
    elif out.dim() >= 3 and pool == "flatten":
        out = out.flatten(1)
    elif out.dim() == 3:
        out = out.mean(dim=1) if pool == "mean" else out[:, 0]
    elif out.dim() >= 4:
        out = out.mean(dim=tuple(range(2, out.dim())))
    return out.to("cpu", torch.float32, copy=True)


def extract(
    model: torch.nn.Module,
    loader: Iterable[Any],
    layers: Sequence[str],
    device: Any,
    max_batches: int | None = None,
    pool: str = "mean",
    with_labels: bool = False,
    call: Callable[[torch.nn.Module, Any], Any] | None = None,
) -> Any:
    """Collect `{layer: (N, D) float32 CPU tensor}` for the named modules.

    `loader` yields an input tensor, or a tuple/list whose first element is the
    input (and second the labels, used with `with_labels`, which returns
    `(features, labels)`). Pooling: `(N, C, H, W)` is averaged over space;
    `(N, T, D)` is averaged over tokens (`pool="mean"`) or reduced to the first
    token (`"cls"`); `"flatten"` flattens everything after the batch dimension.
    The model runs in eval mode under `torch.no_grad()`; hooks and train/eval
    modes are restored even when the model raises.
    """
    if pool not in ("mean", "cls", "flatten"):
        raise ValueError(f"pool must be 'mean', 'cls' or 'flatten', not {pool!r}")
    modules = dict(model.named_modules())
    for name in layers:
        if name.partition(":")[0] not in modules:
            available = ", ".join(repr(n) for n in list(modules)[:8])
            raise KeyError(f"unknown layer {name!r}; some available names: {available}")
    chunks: dict[str, list[torch.Tensor]] = {name: [] for name in layers}
    handles = []
    try:
        for name in layers:

            def hook(_module: Any, _args: Any, output: Any, _name: str = name) -> None:
                chunks[_name].append(_pool(select_output(output, _name), pool))

            handles.append(modules[name.partition(":")[0]].register_forward_hook(hook))
        label_chunks: list[torch.Tensor] = []
        with preserved(model), torch.no_grad():
            for index, batch in enumerate(loader):
                if max_batches is not None and index >= max_batches:
                    break
                if with_labels:
                    if not isinstance(batch, (list, tuple)) or len(batch) < 2:
                        raise ValueError("with_labels needs batches of (inputs, labels)")
                    label_chunks.append(torch.as_tensor(batch[1]).detach().cpu())
                inputs = to_device(_inputs_of(batch), device)
                call_model(model, inputs, call)
    finally:
        for handle in handles:
            handle.remove()
    features: dict[str, torch.Tensor] = {}
    for name in layers:
        if not chunks[name]:
            raise ValueError(f"layer {name!r} produced no output (no batches, or not used)")
        features[name] = torch.cat(chunks[name], dim=0)
    if with_labels:
        return features, torch.cat(label_chunks, dim=0)
    return features


# --- spectrum metrics ----------------------------------------------------------


def _centered(x: torch.Tensor) -> torch.Tensor:
    x = x.detach().to("cpu", torch.float64)
    return x - x.mean(dim=0, keepdim=True)


def _svals(x: torch.Tensor) -> torch.Tensor:
    return torch.linalg.svdvals(_centered(x))


def _normalised(s: torch.Tensor) -> torch.Tensor:
    total = s.sum()
    return s / total if total > 1e-300 else torch.zeros_like(s)


def _erank(s: torch.Tensor) -> float:
    p = _normalised(s)
    p = p[p > 0]
    if p.numel() == 0:
        return 0.0
    return float(torch.exp(-(p * p.log()).sum()))


def _pratio(s: torch.Tensor) -> float:
    eig = s.pow(2)  # proportional to the covariance eigenvalues; the ratio is scale-free
    denominator = eig.pow(2).sum()
    return float(eig.sum().pow(2) / denominator) if denominator > 1e-300 else 0.0


def singular_spectrum(x: torch.Tensor, top: int = 64) -> torch.Tensor:
    """Singular values of the centred features, normalised to sum to 1, largest first."""
    return _normalised(_svals(x))[:top]


def effective_rank(x: torch.Tensor) -> float:
    """`exp(entropy)` of the normalised singular values (Roy & Vetterli; RankMe)."""
    return _erank(_svals(x))


def participation_ratio(x: torch.Tensor) -> float:
    """`(sum of covariance eigenvalues)^2 / sum of their squares`."""
    return _pratio(_svals(x))


# --- similarity ------------------------------------------------------------------


def _gram(xc: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    gram = xc @ xc.T
    return gram, gram.pow(2).sum().sqrt()


class _Layer:
    """One layer's features, and what linear CKA needs from them alone, each made once.

    A layer at most N wide keeps its centred features. A wider one is only ever compared in
    the Gram form, so it keeps its N x N Gram matrix instead, made from the same centring.
    """

    def __init__(self, x: torch.Tensor) -> None:
        self.x = x.flatten(1)
        self.n, self.d = self.x.shape
        self.centred: torch.Tensor | None = None
        self._constant: bool | None = None
        self._norm: torch.Tensor | None = None
        self._gram: tuple[torch.Tensor, torch.Tensor] | None = None

    def constant(self) -> bool:
        """Whether every example has the same features. The first call centres them."""
        if self._constant is None:
            xc = _centered(self.x)
            self._constant = bool(xc.abs().max() < 1e-12)
            if self.d <= self.n:
                self.centred = xc
            elif not self._constant:
                self._gram = _gram(xc)
        return self._constant

    def norm(self) -> torch.Tensor:
        if self._norm is None:
            self._norm = (self.centred.T @ self.centred).pow(2).sum().sqrt()
        return self._norm

    def gram(self) -> tuple[torch.Tensor, torch.Tensor]:
        if self._gram is None:
            self._gram = _gram(self.centred)
        return self._gram


def _cka(a: _Layer, b: _Layer) -> float:
    if a.n != b.n:
        raise ValueError("x and y need the same number of examples")
    # Past this test both layers are centred, so what is asked of them below exists.
    if a.constant() or b.constant():
        return 0.0
    if max(a.d, b.d) <= a.n:
        cross = (b.centred.T @ a.centred).pow(2).sum()
        norm_x, norm_y = a.norm(), b.norm()
    else:
        (gram_x, norm_x), (gram_y, norm_y) = a.gram(), b.gram()
        cross = (gram_x * gram_y).sum()
    denominator = norm_x * norm_y
    if denominator < 1e-300:
        return 0.0
    return float((cross / denominator).clamp(0.0, 1.0))


def linear_cka(x: torch.Tensor, y: torch.Tensor) -> float:
    """Centred linear CKA between `(N, D1)` and `(N, D2)` features, in [0, 1].

    Uses the feature-space form when both dimensions are at most N and the Gram
    form otherwise, so the matrices it builds are always the smaller ones.
    """
    return _cka(_Layer(x), _Layer(y))


def cka_matrix(
    features_a: dict[str, torch.Tensor], features_b: dict[str, torch.Tensor] | None = None
) -> tuple[list[str], list[str], torch.Tensor]:
    """CKA between each layer of `features_a` (rows) and of `features_b` (columns).

    With `features_b=None` the layers are compared with themselves; the matrix is
    then exactly symmetric with a unit diagonal. Returns `(rows, cols, matrix)`
    where `matrix` is a float64 `(len(rows), len(cols))` tensor.
    """
    rows = list(features_a)
    # Each layer is centred, and its norm or Gram matrix made, once for the whole matrix.
    layers_a = {name: _Layer(x) for name, x in features_a.items()}
    if features_b is None:
        matrix = torch.zeros(len(rows), len(rows), dtype=torch.float64)
        for i, a in enumerate(rows):
            for j in range(i, len(rows)):
                value = _cka(layers_a[a], layers_a[rows[j]])
                matrix[i, j] = matrix[j, i] = value
        return rows, list(rows), matrix
    cols = list(features_b)
    layers_b = {name: _Layer(x) for name, x in features_b.items()}
    matrix = torch.zeros(len(rows), len(cols), dtype=torch.float64)
    for i, a in enumerate(rows):
        for j, b in enumerate(cols):
            matrix[i, j] = _cka(layers_a[a], layers_b[b])
    return rows, cols, matrix


# --- SSL metrics -------------------------------------------------------------------


def _unit(z: torch.Tensor) -> torch.Tensor:
    z = z.detach().to("cpu", torch.float64).flatten(1)
    return z / z.norm(dim=1, keepdim=True).clamp(min=1e-12)


def alignment_uniformity(
    z1: torch.Tensor, z2: torch.Tensor, t: float = 2.0, max_pairs: int = 2000, seed: int = 0
) -> dict[str, float]:
    """Alignment and uniformity of Wang & Isola (2020); lower is better for both.

    Alignment is the mean squared distance between the positive pairs
    `(z1[i], z2[i])` of the L2-normalised embeddings. Uniformity is
    `log mean exp(-t * d^2)` over distinct pairs within `z1`, on a seeded
    subsample of at most `max_pairs` points.
    """
    n = min(z1.shape[0], z2.shape[0])
    a, b = _unit(z1[:n]), _unit(z2[:n])
    alignment = float((a - b).pow(2).sum(dim=1).mean()) if n else 0.0
    if n > max_pairs:
        generator = torch.Generator().manual_seed(seed)
        a = a[torch.randperm(n, generator=generator)[:max_pairs]]
    if a.shape[0] < 2:
        return {"alignment": alignment, "uniformity": 0.0}
    squared = torch.cdist(a, a).pow(2)
    upper = torch.triu_indices(a.shape[0], a.shape[0], offset=1)
    uniformity = torch.log(torch.exp(-t * squared[upper[0], upper[1]]).mean())
    return {"alignment": alignment, "uniformity": float(uniformity)}


# --- probes ------------------------------------------------------------------------


def split(
    features: torch.Tensor, labels: torch.Tensor, test_fraction: float = 0.2, seed: int = 0
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Seeded random split into `(train_x, train_y, test_x, test_y)`, neither part empty."""
    n = features.shape[0]
    if n < 2:
        raise ValueError("need at least two examples to split")
    permutation = torch.randperm(n, generator=torch.Generator().manual_seed(seed))
    n_test = min(max(1, round(n * test_fraction)), n - 1)
    test, train = permutation[:n_test], permutation[n_test:]
    return features[train], labels[train], features[test], labels[test]


def _class_indices(train_y: torch.Tensor, test_y: torch.Tensor) -> tuple[torch.Tensor, ...]:
    both = torch.cat([train_y.flatten().cpu(), test_y.flatten().cpu()])
    classes, inverse = torch.unique(both, return_inverse=True)
    n_train = train_y.numel()
    return inverse[:n_train], inverse[n_train:], torch.tensor(classes.numel())


def knn_probe(
    train_x: torch.Tensor,
    train_y: torch.Tensor,
    test_x: torch.Tensor,
    test_y: torch.Tensor,
    k: int = 20,
    temperature: float = 0.07,
) -> float:
    """Weighted kNN accuracy on cosine similarity (Wu et al. 2018); `k` is capped."""
    train, test = _unit(train_x), _unit(test_x)
    y_train, y_test, n_classes = _class_indices(train_y, test_y)
    k = max(1, min(k, train.shape[0]))
    correct = 0
    for start in range(0, test.shape[0], 1024):
        similarity = test[start : start + 1024] @ train.T
        top, index = similarity.topk(k, dim=1)
        weights = torch.exp(top / temperature)
        votes = torch.zeros(top.shape[0], int(n_classes), dtype=torch.float64)
        votes.scatter_add_(1, y_train[index], weights)
        correct += int((votes.argmax(dim=1) == y_test[start : start + 1024]).sum())
    return correct / max(1, test.shape[0])


def linear_probe(
    train_x: torch.Tensor,
    train_y: torch.Tensor,
    test_x: torch.Tensor,
    test_y: torch.Tensor,
    epochs: int = 200,
    lr: float = 0.1,
    weight_decay: float = 1e-4,
    seed: int = 0,
) -> float:
    """Multinomial logistic regression on standardised features, trained full-batch on the CPU.

    The standardisation statistics come from the training split only.
    """
    train = train_x.detach().to("cpu", torch.float64).flatten(1)
    test = test_x.detach().to("cpu", torch.float64).flatten(1)
    mean = train.mean(dim=0, keepdim=True)
    std = train.std(dim=0, keepdim=True, unbiased=False)
    std = torch.where(std < 1e-8, torch.ones_like(std), std)
    train = ((train - mean) / std).float()
    test = ((test - mean) / std).float()
    y_train, y_test, n_classes = _class_indices(train_y, test_y)
    generator = torch.Generator().manual_seed(seed)
    weight = (
        0.01 * torch.randn(train.shape[1], int(n_classes), generator=generator)
    ).requires_grad_()
    bias = torch.zeros(int(n_classes), requires_grad=True)
    optimizer = torch.optim.Adam([weight, bias], lr=lr, weight_decay=weight_decay)
    with torch.enable_grad():
        for _ in range(epochs):
            optimizer.zero_grad()
            loss = torch.nn.functional.cross_entropy(train @ weight + bias, y_train)
            loss.backward()
            optimizer.step()
    with torch.no_grad():
        predicted = (test @ weight + bias).argmax(dim=1)
    return float((predicted == y_test).float().mean())


# --- projection --------------------------------------------------------------------


def pca_2d(x: torch.Tensor) -> tuple[torch.Tensor, list[float]]:
    """Project onto the top two principal components: `(points (N, 2), [r1, r2])`.

    `r1` and `r2` are the shares of the total variance the two axes explain.
    Signs are fixed so the result is deterministic.
    """
    centred = _centered(x.flatten(1))
    n, d = centred.shape
    points = torch.zeros(n, 2, dtype=torch.float64)
    explained = [0.0, 0.0]
    if n == 0 or d == 0:
        return points, explained
    u, s, vt = torch.linalg.svd(centred, full_matrices=False)
    total = s.pow(2).sum()
    for i in range(min(2, s.numel())):
        sign = torch.sign(vt[i, vt[i].abs().argmax()]) or 1.0
        points[:, i] = u[:, i] * s[i] * sign
        explained[i] = float(s[i].pow(2) / total) if total > 1e-300 else 0.0
    return points, explained


# --- generative / latent-variable helpers -------------------------------------------


def kl_per_dimension(mu: torch.Tensor, log_var: torch.Tensor) -> torch.Tensor:
    """Mean over examples of KL(N(mu, exp(log_var)) || N(0, 1)), per dimension `(D,)`."""
    mu = mu.detach().to("cpu", torch.float64)
    log_var = log_var.detach().to("cpu", torch.float64)
    return (0.5 * (mu.pow(2) + log_var.exp() - log_var - 1.0)).mean(dim=0)


def active_units(mu: torch.Tensor, threshold: float = 0.01) -> int:
    """Number of dimensions whose posterior mean varies across examples by more than `threshold`."""
    mu = mu.detach().to("cpu", torch.float64)
    return int((mu.var(dim=0, unbiased=False) > threshold).sum())


def _as_images(out: torch.Tensor, image_shape: tuple[int, int] | None) -> torch.Tensor:
    """Decoder output to `(N, H, W)` or `(N, H, W, 3)` on the CPU."""
    out = out.detach().to("cpu", torch.float32)
    if out.dim() == 2:
        if image_shape is None:
            side = math.isqrt(out.shape[1])
            if side * side != out.shape[1]:
                raise ValueError(
                    f"cannot infer the image shape of {out.shape[1]} values; pass image_shape"
                )
            image_shape = (side, side)
        return out.reshape(out.shape[0], *image_shape)
    if out.dim() == 3:
        return out
    if out.dim() == 4 and out.shape[1] == 1:
        return out[:, 0]
    if out.dim() == 4 and out.shape[1] == 3:
        return out.permute(0, 2, 3, 1)
    raise ValueError(f"unsupported decoder output shape {tuple(out.shape)}")


def latent_traversal(
    decode: Callable[[torch.Tensor], torch.Tensor],
    z: torch.Tensor,
    dims: Sequence[int],
    span: float = 3.0,
    steps: int = 9,
    image_shape: tuple[int, int] | None = None,
) -> torch.Tensor:
    """One image: a row per dimension in `dims`, that dimension swept over `[-span, span]`.

    `z` is a single latent vector `(D,)`. Returns `(H_total, W_total)` or
    `(H_total, W_total, 3)` with values clamped to [0, 1].
    """
    base = z.detach().to("cpu", torch.float32).flatten()
    values = torch.linspace(-span, span, steps)
    rows = []
    with torch.no_grad():
        for dim in dims:
            batch = base.repeat(steps, 1)
            batch[:, dim] = values
            images = _as_images(decode(batch), image_shape).clamp(0.0, 1.0)
            rows.append(torch.cat(list(images), dim=1))  # side by side along the width
    return torch.cat(rows, dim=0)


# --- recording ---------------------------------------------------------------------


def _record(
    sink: Sink | None,
    kind: str,
    name: str,
    data: dict[str, Any],
    title: str,
    params: dict[str, Any],
    seconds: float,
    images: dict[str, torch.Tensor] | None = None,
    image_scale: int = 1,
) -> None:
    if sink is not None:
        sink.record(
            kind,
            name,
            data,
            title=title,
            params=params,
            images=images,
            seconds=seconds,
            image_scale=image_scale,
        )


def _suffix(sink: Sink | None) -> str:
    return sink.suffix() if sink is not None else ""


def _collapse(rank: float, samples: int, width: int) -> dict[str, Any]:
    attainable = min(max(0, samples - 1), width)
    threshold = _COLLAPSE_FRACTION * width
    limited = attainable < threshold
    return {
        "attainable_rank": attainable,
        "collapsed": None if limited else bool(rank < threshold),
        "collapse_reason": "insufficient_samples" if limited else None,
    }


def representation_report(
    sink: Sink | None, features: dict[str, torch.Tensor], top: int = 64
) -> dict[str, Any]:
    """Effective rank, participation ratio and singular spectrum per layer."""
    with timer() as clock:
        layers, spectrum = [], {}
        for name, x in features.items():
            s = _svals(x)
            rank = _erank(s)
            layers.append(
                {
                    "layer": name,
                    "dim": int(x.shape[1]),
                    "samples": int(x.shape[0]),
                    "effective_rank": rank,
                    "participation_ratio": _pratio(s),
                    **_collapse(rank, int(x.shape[0]), int(x.shape[1])),
                }
            )
            spectrum[name] = [float(v) for v in _normalised(s)[:top]]
        data = {"layers": layers, "spectrum": spectrum}
    _record(
        sink,
        "representation",
        f"representation{_suffix(sink)}",
        data,
        "Representation rank and spectrum",
        {"layers": list(features), "top": top},
        clock.seconds,
    )
    return data


def cka_report(
    sink: Sink | None,
    features_a: dict[str, torch.Tensor],
    features_b: dict[str, torch.Tensor] | None = None,
    label_a: str = "layers",
    label_b: str | None = None,
) -> dict[str, Any]:
    """CKA similarity between layers, of one model against itself or against another."""
    with timer() as clock:
        rows, cols, matrix = cka_matrix(features_a, features_b)
        data = {
            "rows": rows,
            "cols": cols,
            "matrix": matrix.tolist(),
            "row_label": label_a,
            "col_label": label_b or label_a,
        }
    _record(
        sink,
        "cka",
        f"cka{_suffix(sink)}",
        data,
        "Layer similarity (linear CKA)",
        {"rows": rows, "cols": cols, "method": "linear_cka"},
        clock.seconds,
    )
    return data


def probe_report(
    sink: Sink | None,
    features: dict[str, torch.Tensor],
    labels: torch.Tensor,
    test_fraction: float = 0.2,
    k: int = 20,
    seed: int = 0,
    linear: bool = True,
    knn: bool = True,
) -> dict[str, Any]:
    """Linear and kNN probe accuracy of each layer on a held-out split."""
    with timer() as clock:
        probes = []
        for name, x in features.items():
            train_x, train_y, test_x, test_y = split(x, labels, test_fraction, seed)
            common = {
                "layer": name,
                "n_train": int(train_x.shape[0]),
                "n_test": int(test_x.shape[0]),
                "classes": int(torch.unique(labels).numel()),
                "chance": float(torch.bincount(torch.unique(test_y, return_inverse=True)[1]).max())
                / test_y.numel(),
            }
            if linear:
                accuracy = linear_probe(train_x, train_y, test_x, test_y, seed=seed)
                probes.append({**common, "kind": "linear", "accuracy": accuracy})
            if knn:
                accuracy = knn_probe(train_x, train_y, test_x, test_y, k=k)
                probes.append({**common, "kind": "knn", "accuracy": accuracy})
        data = {"probes": probes}
    _record(
        sink,
        "probe",
        f"probe{_suffix(sink)}",
        data,
        "Linear and kNN probes",
        {
            "layers": list(features),
            "test_fraction": test_fraction,
            "k": k,
            "seed": seed,
            "linear": linear,
            "knn": knn,
        },
        clock.seconds,
    )
    return data


def embedding_report(
    sink: Sink | None,
    features: dict[str, torch.Tensor],
    labels: torch.Tensor | None = None,
    layer: str | None = None,
    max_points: int = 2000,
    seed: int = 0,
    label_names: Sequence[str] | None = None,
) -> dict[str, Any]:
    """PCA scatter of one layer (default: the last). The PCA is fitted on the subsample.

    `label_names[i]` is the name of label `i`; with it the picture's legend says "Italian"
    and not "class 7".
    """
    with timer() as clock:
        layer = layer if layer is not None else list(features)[-1]
        x = features[layer]
        if x.shape[0] > max_points:
            generator = torch.Generator().manual_seed(seed)
            index = torch.randperm(x.shape[0], generator=generator)[:max_points].sort().values
            x = x[index]
            labels = labels[index] if labels is not None else None
        points, explained = pca_2d(x)
        data = {
            "layer": layer,
            "method": "pca",
            "points": points.tolist(),
            "labels": [int(v) for v in labels.flatten().long()] if labels is not None else None,
            "explained": explained,
        }
        if label_names is not None and labels is not None:
            data["label_names"] = [str(name) for name in label_names]
    _record(
        sink,
        "embedding_2d",
        f"embedding{_suffix(sink)}",
        data,
        f"Embedding of {layer} (PCA)",
        {"layer": layer, "max_points": max_points, "seed": seed},
        clock.seconds,
    )
    return data


def ssl_report(
    sink: Sink | None, z1: torch.Tensor, z2: torch.Tensor, t: float = 2.0
) -> dict[str, Any]:
    """Alignment, uniformity and effective rank of embeddings of two augmented views."""
    with timer() as clock:
        n = min(z1.shape[0], z2.shape[0])
        z1, z2 = z1[:n].flatten(1), z2[:n].flatten(1)
        scores = alignment_uniformity(z1, z2, t=t)
        rank = effective_rank(z1)
        data = {
            **scores,
            "effective_rank": rank,
            "dim": int(z1.shape[1]),
            "samples": int(n),
            **_collapse(rank, int(n), int(z1.shape[1])),
        }
    _record(
        sink, "ssl", f"ssl{_suffix(sink)}", data, "SSL embedding quality", {"t": t}, clock.seconds
    )
    return data


def latent_report(
    sink: Sink | None,
    mu: torch.Tensor,
    log_var: torch.Tensor,
    decode: Callable[[torch.Tensor], torch.Tensor] | None = None,
    image_shape: tuple[int, int] | None = None,
    dims: int = 8,
    span: float = 3.0,
    steps: int = 9,
) -> dict[str, Any]:
    """KL per latent dimension, active units, and a traversal of the most informative dimensions."""
    with timer() as clock:
        kl = kl_per_dimension(mu, log_var)
        latent_dim = int(kl.numel())
        active = active_units(mu)
        chosen = [int(i) for i in kl.argsort(descending=True)[: min(dims, latent_dim)]]
        image = None
        if decode is not None:
            start = mu.detach().to("cpu", torch.float32).mean(dim=0)
            image = latent_traversal(decode, start, chosen, span, steps, image_shape)
        data = {
            "latent_dim": latent_dim,
            "kl_per_dim": [float(v) for v in kl],
            "active_units": active,
            "posterior_collapse": bool(active < latent_dim / 2),
            "traversal_key": "traversal" if image is not None else None,
            "traversal_dims": chosen if image is not None else [],
        }
    scale = max(1, min(16, 384 // max(1, image.shape[1]))) if image is not None else 1
    _record(
        sink,
        "latent",
        f"latent{_suffix(sink)}",
        data,
        "Latent space",
        {"dims": dims, "span": span, "steps": steps, "has_decoder": decode is not None},
        clock.seconds,
        images={"traversal": image} if image is not None else None,
        image_scale=scale,
    )
    return data


# --- entry points for `tt analyze` ------------------------------------------------------


def _opt_int(opts: dict, name: str, default: int | None) -> int | None:
    value = opts.get(name, default)
    return None if value is None else int(value)


def _features(ctx: Context, opts: dict, loader: Any, with_labels: bool = False) -> Any:
    """The layers' features over a loader. Analyses that ask for the same pass share it."""
    max_batches, pool = _opt_int(opts, "max_batches", 8), opts.get("pool", "mean")
    key = ("features", id(loader), tuple(ctx.layers), max_batches, pool, with_labels, id(ctx.call))
    if key not in ctx.cache:
        ctx.cache[key] = extract(
            ctx.model,
            loader,
            ctx.layers,
            ctx.device,
            max_batches=max_batches,
            pool=pool,
            with_labels=with_labels,
            call=ctx.call,
        )
    return ctx.cache[key]


def _run_representation(ctx: Context, sink: Sink, opts: dict) -> None:
    require(ctx, "loader", "layers")
    representation_report(sink, _features(ctx, opts, ctx.loader), top=int(opts.get("top", 64)))


def _run_cka(ctx: Context, sink: Sink, opts: dict) -> None:
    require(ctx, "loader", "layers")
    cka_report(sink, _features(ctx, opts, ctx.loader))


def _run_probe(ctx: Context, sink: Sink, opts: dict) -> None:
    require(ctx, "labelled_loader", "layers")
    features, labels = _features(ctx, opts, ctx.labelled_loader, with_labels=True)
    probe_report(
        sink,
        features,
        labels,
        test_fraction=float(opts.get("test_fraction", 0.2)),
        k=int(opts.get("k", 20)),
        seed=int(opts.get("seed", 0)),
    )


def _run_embedding(ctx: Context, sink: Sink, opts: dict) -> None:
    require(ctx, "layers")
    if ctx.labelled_loader is None and ctx.loader is None:
        raise Skip("needs labelled_loader or loader in the analysis context")
    labels = None
    if ctx.labelled_loader is not None:
        features, labels = _features(ctx, opts, ctx.labelled_loader, with_labels=True)
    else:
        features = _features(ctx, opts, ctx.loader)
    # The dashboard has always looked for these names in the result, and nothing wrote them:
    # twenty cuisines were drawn as "class 0" to "class 19" (2026-11-18). `group_names` is
    # for a spec whose groups are not the classes its `forward` scores.
    names = ctx.extra.get("group_names") or ctx.extra.get("class_names")
    embedding_report(sink, features, labels, seed=int(opts.get("seed", 0)), label_names=names)


def _run_ssl(ctx: Context, sink: Sink, opts: dict) -> None:
    require(ctx, "encode")
    pairs = ctx.extra.get("pairs")
    if pairs is None:
        raise Skip("needs ctx.extra['pairs'], an iterable of (view1, view2) batches")
    max_batches = _opt_int(opts, "max_batches", 8)
    first: list[torch.Tensor] = []
    second: list[torch.Tensor] = []
    with preserved(ctx.model), torch.no_grad():
        for index, (view1, view2) in enumerate(pairs):
            if max_batches is not None and index >= max_batches:
                break
            for views, view in ((first, view1), (second, view2)):
                out = ctx.encode(to_device(view, ctx.device))
                views.append(out.detach().to("cpu", torch.float32).flatten(1))
    if not first:
        raise Skip("ctx.extra['pairs'] yielded no batches")
    ssl_report(sink, torch.cat(first), torch.cat(second), t=float(opts.get("t", 2.0)))


def _run_latent(ctx: Context, sink: Sink, opts: dict) -> None:
    require(ctx, "posterior", "loader")
    max_batches = _opt_int(opts, "max_batches", 8)
    mus: list[torch.Tensor] = []
    log_vars: list[torch.Tensor] = []
    with preserved(ctx.model), torch.no_grad():
        for index, batch in enumerate(ctx.loader):
            if max_batches is not None and index >= max_batches:
                break
            mu, log_var = ctx.posterior(to_device(_inputs_of(batch), ctx.device))
            mus.append(mu.detach().to("cpu", torch.float32))
            log_vars.append(log_var.detach().to("cpu", torch.float32))
    if not mus:
        raise Skip("the loader yielded no batches")
    decode_on_device = ctx.decode

    def decode(z: torch.Tensor) -> torch.Tensor:
        assert decode_on_device is not None
        return decode_on_device(z.to(ctx.device))

    shape = ctx.extra.get("image_shape")
    with preserved(ctx.model), torch.no_grad():
        latent_report(
            sink,
            torch.cat(mus),
            torch.cat(log_vars),
            decode=decode if decode_on_device is not None else None,
            image_shape=tuple(shape) if shape is not None else None,
            dims=int(opts.get("dims", 8)),
            span=float(opts.get("span", 3.0)),
            steps=int(opts.get("steps", 9)),
        )


ANALYSES: dict[str, Callable[[Context, Sink, dict], None]] = {
    "representation": _run_representation,
    "cka": _run_cka,
    "probe": _run_probe,
    "embedding": _run_embedding,
    "ssl": _run_ssl,
    "latent": _run_latent,
}
