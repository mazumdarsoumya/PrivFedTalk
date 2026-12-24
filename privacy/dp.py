"""Differential privacy for LoRA adapter releases and federated aggregation.

Threat model handled here: an honest-but-curious server (or anyone who sees a released
adapter or an aggregate) tries to learn about one client's training video. The protected
unit is the whole client (user-level DP): neighbouring datasets differ in all data of one
speaker. Each client update is clipped to L2 norm C, so one client changes the sum by at
most C (add/remove neighbouring relation). Gaussian noise N(0, (sigma*C)^2 I) is added to
the sum before it is released.

Accounting: Renyi DP of the Gaussian mechanism with sensitivity C and noise sigma*C is
eps_RDP(alpha) = alpha / (2 sigma^2) (Mironov 2017). T releases compose additively. RDP is
converted to (eps, delta) with the bound of Canonne, Kamath and Steinke (2020):
eps = eps_RDP(alpha) + log((alpha-1)/alpha) - (log(delta) + log(alpha)) / (alpha-1).
Full participation (no subsampling amplification) is assumed, as in the PrivFedTalk runs.
For a single release the exact analytic Gaussian mechanism (Balle and Wang 2018) is also
given, which is tighter.
"""
from __future__ import annotations

import math

import numpy as np
from scipy.optimize import brentq
from scipy.stats import norm

ALPHAS = np.concatenate([np.linspace(1.01, 10, 200), np.arange(11, 257)])


def clip(update: np.ndarray, c: float) -> tuple[np.ndarray, float]:
    """Scale `update` so its L2 norm is at most c. Returns (clipped, original_norm)."""
    n = float(np.linalg.norm(update))
    return (update * min(1.0, c / n) if n > 0 else update.copy()), n


def gaussian_noise(shape, sigma: float, c: float, rng: np.random.Generator) -> np.ndarray:
    return rng.normal(0.0, sigma * c, size=shape)


def private_sum(updates: list[np.ndarray], c: float, sigma: float, rng: np.random.Generator):
    """Clip every client update to norm c, sum, add N(0, (sigma c)^2). Returns (noisy_sum, norms)."""
    clipped, norms = zip(*(clip(u, c) for u in updates))
    s = np.sum(clipped, axis=0)
    return s + gaussian_noise(s.shape, sigma, c, rng), list(norms)


def rdp_epsilon(sigma: float, rounds: int, delta: float) -> tuple[float, float]:
    """(eps, best_alpha) for `rounds` Gaussian releases with noise multiplier sigma."""
    a = ALPHAS
    rdp = rounds * a / (2.0 * sigma ** 2)
    eps = rdp + np.log((a - 1) / a) - (np.log(delta) + np.log(a)) / (a - 1)
    i = int(np.argmin(eps))
    return float(eps[i]), float(a[i])


def analytic_gaussian_delta(eps: float, sigma: float) -> float:
    """Exact delta of one Gaussian release with sensitivity 1 and noise std sigma (Balle & Wang 2018)."""
    return float(norm.cdf(1 / (2 * sigma) - eps * sigma) - math.exp(eps + norm.logcdf(-1 / (2 * sigma) - eps * sigma)))


def analytic_gaussian_epsilon(sigma: float, delta: float) -> float:
    """Smallest eps with delta(eps) <= delta for a single release."""
    if analytic_gaussian_delta(0.0, sigma) <= delta:
        return 0.0
    return float(brentq(lambda e: analytic_gaussian_delta(e, sigma) - delta, 0.0, 1e6))


def sigma_for_epsilon(eps: float, rounds: int, delta: float) -> float:
    """Noise multiplier that gives (eps, delta) after `rounds` releases under the RDP bound."""
    return float(brentq(lambda s: rdp_epsilon(s, rounds, delta)[0] - eps, 1e-3, 1e4))
