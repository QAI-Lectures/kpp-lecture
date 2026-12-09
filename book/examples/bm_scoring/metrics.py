"""Sampling-quality metrics for Boltzmann-machine augmentation.

All distances are computed on the visible layer (the latent vector). The hidden
layer is a sampling auxiliary and is ignored here. Normalised Hamming distance
is ``hamming / d`` in ``[0, 1]``; two independent random binary vectors have an
expected value near 0.5.
"""

from __future__ import annotations

import numpy as np
import torch

__all__ = [
    "visible",
    "pairwise_hamming",
    "hamming_matrix",
    "unique_ratio",
    "cluster_count",
    "novelty_to_train",
    "exact_copies",
    "hamiltonian",
    "summarize",
]


def visible(x: np.ndarray, num_visible: int = 128) -> np.ndarray:
    """Take the visible-layer columns and convert them to ``+/-1``."""
    v = np.asarray(x)[:, :num_visible]
    if v.min() >= 0 and v.max() <= 1:
        v = v * 2 - 1
    return v.astype(np.int8)


def pairwise_hamming(z: np.ndarray) -> float:
    """Mean pairwise normalised Hamming distance (smaller means more homogeneous)."""
    z = np.asarray(z, dtype=np.float32)
    if len(z) < 2:
        return 0.0
    gram = z @ z.T
    dist = (z.shape[1] - gram) / 2.0
    iu = np.triu_indices(len(z), k=1)
    return float(dist[iu].mean() / z.shape[1])


def hamming_matrix(z: np.ndarray) -> np.ndarray:
    """Full pairwise normalised Hamming-distance matrix."""
    z = np.asarray(z, dtype=np.float32)
    gram = z @ z.T
    return (z.shape[1] - gram) / 2.0 / z.shape[1]


def unique_ratio(x: np.ndarray) -> float:
    """Fraction of unique rows, counting all columns."""
    x = np.asarray(x)
    return len(np.unique(x, axis=0)) / max(1, len(x))


def cluster_count(z: np.ndarray, thr: float = 0.15) -> int:
    """Greedy threshold clustering; distance <= thr joins a cluster."""
    d = hamming_matrix(z)
    assigned = np.full(len(z), -1)
    cid = 0
    for i in range(len(z)):
        if assigned[i] != -1:
            continue
        members = np.where((d[i] <= thr) & (assigned == -1))[0]
        assigned[members] = cid
        cid += 1
    return cid


def novelty_to_train(z, train, num_visible: int = 128) -> np.ndarray:
    """Minimum normalised Hamming distance from each sample to the training set.

    A value of zero means the sample is an exact copy of a training example.
    """
    z = np.asarray(visible(z, num_visible), dtype=np.float32)
    t = np.asarray(train, dtype=np.float32)
    if t.min() >= 0 and t.max() <= 1:
        t = t * 2 - 1
    d = (z.shape[1] - z @ t.T) / 2.0 / z.shape[1]
    return d.min(axis=1)


def exact_copies(z, train, num_visible: int = 128) -> int:
    """Number of generated samples identical to a training example."""
    z = visible(z, num_visible)
    t = np.asarray(train)
    if t.min() >= 0 and t.max() <= 1:
        t = t * 2 - 1
    t = t.astype(np.int8)
    return int(sum(any(np.array_equal(row, tr) for tr in t) for row in z))


def hamiltonian(model, x) -> np.ndarray:
    """Model energy ``H(x)`` (lower is better); surplus columns are discarded."""
    x = np.asarray(x)
    n_nodes = getattr(model, "num_nodes", None)
    if n_nodes is None:
        n_nodes = getattr(model, "num_visible", 128) + getattr(model, "num_hidden", 32)
    if x.shape[1] > n_nodes:
        x = x[:, :n_nodes]
    with torch.no_grad():
        t = torch.FloatTensor(np.asarray(x, dtype=np.float32))
        return model(t).detach().cpu().numpy()


def summarize(x, model, train, num_visible: int = 128, cluster_thr: float = 0.15) -> dict:
    """Summarise all inexpensive metrics for a batch of binary samples.

    External task scores are deliberately excluded — they are supplied by the
    scorer, not by this module.
    """
    z = visible(x, num_visible)
    nov = novelty_to_train(x, train, num_visible)
    h = hamiltonian(model, x)
    return {
        "n": len(x),
        "unique_rows": int(len(np.unique(np.asarray(x), axis=0))),
        "unique_ratio": unique_ratio(x),
        "hamming_mean": pairwise_hamming(z),
        "clusters": cluster_count(z, cluster_thr),
        "novelty_mean": float(nov.mean()),
        "novelty_min": float(nov.min()),
        "copies": exact_copies(x, train, num_visible),
        "energy_mean": float(h.mean()),
        "energy_std": float(h.std()),
        "energy_min": float(h.min()),
    }
