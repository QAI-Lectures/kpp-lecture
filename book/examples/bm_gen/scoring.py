"""Sequence primitives and an external-scorer protocol for BM augmentation.

The scoring chain is deliberately generic: the BM proposes candidates, and a
user-supplied scorer assigns a task-specific value to each candidate. No scorer
implementation is bundled here — supply one through ``ScoreChain`` or implement
the ``predict`` protocol below.

Only NumPy is required. All paths are relative or supplied by the caller; there
are no machine-specific defaults.
"""

from __future__ import annotations

from pathlib import Path
from typing import Callable, Sequence

import numpy as np

__all__ = [
    "one_hot_encode",
    "contact_map",
    "prototype_ppms",
    "assemble_sequence",
    "ScoreChain",
]

_NUCLEOTIDES = {"A": 0, "G": 1, "C": 2, "T": 3,
                "a": 0, "g": 1, "c": 2, "t": 3, "U": 3, "u": 3}


def one_hot_encode(sequence: str) -> np.ndarray:
    """Encode a nucleotide string as an array of shape ``(1, 4, len(sequence))``.

    Channel order is A, G, C, T; U is mapped to T.
    """
    idx = [_NUCLEOTIDES[ch] for ch in sequence]
    out = np.zeros((1, 4, len(sequence)), dtype=np.float32)
    rows = np.arange(4)
    mask = rows[:, None] == np.asarray(idx)[None, :]
    out[:, mask] = 1.0
    return out


def contact_map(seq: np.ndarray) -> np.ndarray:
    """Build a base-pair contact map from a one-hot sequence of shape ``(4, L)``.

    Complementary pairs (G-C, A-T) and the wobble G-U contribution are summed
    into an ``(L, L)`` matrix with integer-valued entries.
    """
    seq_len = seq.shape[1]
    out = np.zeros((seq_len, seq_len), dtype=np.float32)

    idx = np.argmax(seq, axis=0)
    A, G, C, T = (np.where(idx == k) for k in range(4))

    def pair(i, j, value, threshold):
        out[i, :] = 1
        out[:, j] += value
        out[out < threshold] = 0

    pair(G, C, 2, 3)
    pair(C, G, 2, 3)
    pair(A, T, 1, 2)
    pair(T, A, 1, 2)

    # G-U wobble uses the same channel as T in the encoding above.
    out[G, :] = 1
    out[:, T] += 1
    out[out < 2] = 0
    out[T, :] = 1
    out[:, G] += 1
    out[out < 2] = 0

    return out


def prototype_ppms(seqs: np.ndarray) -> np.ndarray:
    """Vectorised contact maps for a batch of one-hot sequences ``(n, 4, L)``."""
    return np.stack([contact_map(s) for s in np.asarray(seqs)], axis=0)


def assemble_sequence(
    segments: Sequence[str],
    lengths: Sequence[int],
) -> str:
    """Concatenate fixed-length sequence segments.

    ``segments`` and ``lengths`` are supplied by the caller so that no
    task-specific constants are hard-coded in this module.
    """
    if len(segments) != len(lengths):
        raise ValueError("segments and lengths must have the same size")
    parts = []
    for seg, length in zip(segments, lengths):
        if len(seg) != length:
            raise ValueError(f"segment has length {len(seg)}, expected {length}")
        parts.append(seg)
    return "".join(parts)


class ScoreChain:
    """Delegate scoring to an external predictor.

    Parameters
    ----------
    predict
        A callable mapping a batch of encoded samples ``(n, 4, L)`` to a
        one-dimensional array of scores. Supplying it keeps the scoring model
        outside this repository, which is important for reproducibility and
        for licensing reasons.
    """

    def __init__(self, predict: Callable[[np.ndarray], np.ndarray]):
        if not callable(predict):
            raise TypeError("predict must be callable")
        self._predict = predict

    @classmethod
    def from_saved_model(cls, model_path: str | Path) -> "ScoreChain":
        """Load an externally supplied saved model.

        This is an extension point, not an implementation: the loader must be
        provided by the owner of the model. [PLACEHOLDER: supply a documented
        loader in the deployment environment.]
        """
        path = Path(model_path)
        if not path.exists():
            raise FileNotFoundError(f"model not found: {path}")
        raise NotImplementedError(
            "Model loading is environment-specific; pass a predict callable "
            "to ScoreChain directly."
        )

    def score(self, encoded: np.ndarray) -> np.ndarray:
        """Return a one-dimensional score array for a batch of encoded samples."""
        values = np.asarray(self._predict(encoded), dtype=np.float64).reshape(-1)
        if values.size != len(encoded):
            raise ValueError("scorer returned a value count that does not match the batch")
        return values
