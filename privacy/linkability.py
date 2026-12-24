"""Adapter linkability audit: can an observer tell which speaker an adapter belongs to?

Given adapters for S speakers trained with K independent seeds, the attacker holds one
adapter per speaker as a gallery (seed g) and tries to match each probe adapter (another
seed) to its speaker by cosine similarity. Adapters are compared through their effective
updates Delta W_l = B_l A_l / r, concatenated over layers, which removes the A/B
factorization ambiguity. Chance top-1 accuracy is 1/S.

The audit also measures the same attack after the Gaussian mechanism of dp.py
(clip to C, add N(0, (sigma C)^2)), giving an empirical privacy curve to set beside the
formal epsilon.
"""
from __future__ import annotations

import itertools

import numpy as np


def effective_vector(state: dict, rank: int) -> np.ndarray:
    """Flatten B A / r over layers. `state` maps layer -> {'A': (r, din), 'B': (dout, r)}."""
    parts = []
    for name in sorted(state):
        a, b = np.asarray(state[name]["A"], float), np.asarray(state[name]["B"], float)
        parts.append((b @ a / rank).ravel())
    return np.concatenate(parts)


def cosine_matrix(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    xn = x / np.linalg.norm(x, axis=1, keepdims=True)
    yn = y / np.linalg.norm(y, axis=1, keepdims=True)
    return xn @ yn.T


def top1_and_auc(gallery: np.ndarray, probe: np.ndarray) -> dict:
    """Rows of gallery and probe are the same speakers in the same order."""
    s = cosine_matrix(probe, gallery)
    top1 = float(np.mean(np.argmax(s, axis=1) == np.arange(len(s))))
    pos = np.diag(s)
    neg = s[~np.eye(len(s), dtype=bool)]
    # AUC = P(same-speaker similarity > different-speaker similarity)
    auc = float(np.mean(pos[:, None] > neg[None, :]) + 0.5 * np.mean(pos[:, None] == neg[None, :]))
    return dict(top1=top1, auc=auc, same_mean=float(pos.mean()), diff_mean=float(neg.mean()))


def audit(vectors: dict, seeds: list, clip_c: float | None = None, sigma: float = 0.0,
          rng: np.random.Generator | None = None) -> dict:
    """vectors[(speaker, seed)] -> 1-D array. Averages the attack over all ordered seed pairs."""
    speakers = sorted({k[0] for k in vectors})
    rng = rng or np.random.default_rng(0)
    res = []
    for g, p in itertools.permutations(seeds, 2):
        G = np.stack([vectors[(s, g)] for s in speakers])
        P = np.stack([vectors[(s, p)] for s in speakers])
        if clip_c is not None:
            def priv(M):
                n = np.linalg.norm(M, axis=1, keepdims=True)
                M = M * np.minimum(1.0, clip_c / n)
                return M + rng.normal(0, sigma * clip_c, M.shape)
            G, P = priv(G), priv(P)
        res.append(top1_and_auc(G, P))
    out = {k: float(np.mean([r[k] for r in res])) for k in res[0]}
    out.update(n_speakers=len(speakers), chance_top1=1.0 / len(speakers), pairs=len(res))
    return out
