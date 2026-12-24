"""Pairwise-mask secure aggregation (Bonawitz et al., CCS 2017), honest-but-curious server, no dropouts.

Each pair of clients (i, j) shares a seed s_ij (in a deployment, from a Diffie-Hellman key
agreement; here the seeds are given to the function, which is what the server never sees).
Client i uploads y_i = enc(x_i) + sum_{j>i} PRG(s_ij) - sum_{j<i} PRG(s_ji)  (mod 2^32).
The masks cancel in the sum, so the server learns sum_i enc(x_i) and nothing else about any
single x_i beyond what the sum reveals. Values are encoded in fixed point with `frac_bits`
fractional bits; the sum must stay inside the signed 32-bit range.

Not implemented: client dropout recovery (secret-shared seeds), malicious-server defences,
key agreement. A dropped client makes the sum unrecoverable and is reported as an error.
"""
from __future__ import annotations

import numpy as np

MOD = 1 << 32


def encode(x: np.ndarray, frac_bits: int) -> np.ndarray:
    q = np.round(x * (1 << frac_bits)).astype(np.int64)
    if np.any(np.abs(q) >= (1 << 31)):
        raise OverflowError("value outside the fixed-point range")
    return (q % MOD).astype(np.uint64)


def decode(u: np.ndarray, frac_bits: int) -> np.ndarray:
    s = u.astype(np.int64)
    s = np.where(s >= (1 << 31), s - MOD, s)
    return s.astype(np.float64) / (1 << frac_bits)


def prg(seed: int, n: int) -> np.ndarray:
    return np.random.default_rng(seed).integers(0, MOD, size=n, dtype=np.uint64)


def masked_upload(i: int, x: np.ndarray, pair_seeds: dict, n_clients: int, frac_bits: int) -> np.ndarray:
    y = encode(x.ravel(), frac_bits)
    for j in range(n_clients):
        if j == i:
            continue
        m = prg(pair_seeds[(min(i, j), max(i, j))], y.size)
        y = (y + m) % MOD if i < j else (y + MOD - m) % MOD
    return y


def aggregate(uploads: list[np.ndarray], frac_bits: int) -> np.ndarray:
    s = np.zeros_like(uploads[0])
    for u in uploads:
        s = (s + u) % MOD
    return decode(s, frac_bits)


def make_pair_seeds(n_clients: int, rng: np.random.Generator) -> dict:
    return {(i, j): int(rng.integers(0, 2 ** 63)) for i in range(n_clients) for j in range(i + 1, n_clients)}
