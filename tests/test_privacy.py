"""Unit tests for the privacy modules. The tensors here are synthetic test fixtures, not experimental data."""
import math
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from privacy import dp, linkability, secagg  # noqa: E402


def test_clip_bounds_norm():
    rng = np.random.default_rng(0)
    for _ in range(100):
        u = rng.normal(size=500) * rng.uniform(0.01, 10)
        c, n = dp.clip(u, 1.0)
        assert np.linalg.norm(c) <= 1.0 + 1e-12
        if n <= 1.0:
            assert np.allclose(c, u)


def test_noise_std():
    rng = np.random.default_rng(1)
    z = dp.gaussian_noise((200000,), sigma=2.0, c=0.5, rng=rng)
    assert abs(z.std() - 1.0) < 0.01


def test_analytic_gaussian_known_value():
    # delta(eps) is decreasing in eps and the solver inverts it
    for s in [0.5, 1.0, 3.0]:
        e = dp.analytic_gaussian_epsilon(s, 1e-5)
        assert abs(dp.analytic_gaussian_delta(e, s) - 1e-5) < 1e-9
    # classic sufficient condition: sigma = sqrt(2 ln(1.25/delta))/eps gives (eps, delta) for eps<1
    eps, delta = 0.5, 1e-5
    s = math.sqrt(2 * math.log(1.25 / delta)) / eps
    assert dp.analytic_gaussian_epsilon(s, delta) <= eps


def test_rdp_monotone_and_inverse():
    e1, _ = dp.rdp_epsilon(1.0, 3, 1e-5)
    e2, _ = dp.rdp_epsilon(2.0, 3, 1e-5)
    e3, _ = dp.rdp_epsilon(2.0, 6, 1e-5)
    assert e1 > e2 and e3 > e2
    s = dp.sigma_for_epsilon(8.0, 3, 1e-5)
    assert abs(dp.rdp_epsilon(s, 3, 1e-5)[0] - 8.0) < 1e-6
    # RDP composition is never tighter than the exact single-release bound
    assert dp.rdp_epsilon(2.0, 1, 1e-5)[0] >= dp.analytic_gaussian_epsilon(2.0, 1e-5) - 1e-9


def test_secagg_sum_exact_and_masks_hide():
    rng = np.random.default_rng(2)
    n, d, fb = 8, 64000, 20
    xs = [rng.normal(scale=1e-3, size=d) for _ in range(n)]
    seeds = secagg.make_pair_seeds(n, rng)
    ups = [secagg.masked_upload(i, xs[i], seeds, n, fb) for i in range(n)]
    agg = secagg.aggregate(ups, fb)
    assert np.max(np.abs(agg - np.sum(xs, axis=0))) <= n * 2 ** -(fb + 1) + 1e-12
    # one masked upload is uncorrelated with its input
    u0 = secagg.decode(ups[0], fb)
    assert abs(np.corrcoef(u0, xs[0])[0, 1]) < 0.02


def test_secagg_dropout_breaks_sum():
    rng = np.random.default_rng(3)
    n, d, fb = 4, 1000, 20
    xs = [rng.normal(scale=1e-3, size=d) for _ in range(n)]
    seeds = secagg.make_pair_seeds(n, rng)
    ups = [secagg.masked_upload(i, xs[i], seeds, n, fb) for i in range(n)]
    partial = secagg.aggregate(ups[:-1], fb)
    assert np.max(np.abs(partial - np.sum(xs[:-1], axis=0))) > 1.0


def test_linkability_detects_shared_identity_and_noise_destroys_it():
    rng = np.random.default_rng(4)
    S, d = 32, 5000
    ident = rng.normal(size=(S, d))
    vec = {(s, k): ident[s] + 0.5 * rng.normal(size=d) for s in range(S) for k in (42, 123, 2026)}
    clean = linkability.audit(vec, [42, 123, 2026])
    assert clean["top1"] > 0.95
    noisy = linkability.audit(vec, [42, 123, 2026], clip_c=1.0, sigma=50.0, rng=rng)
    assert noisy["top1"] < 0.25


def test_effective_vector_factor_invariance():
    rng = np.random.default_rng(5)
    a, b = rng.normal(size=(4, 32)), rng.normal(size=(32, 4))
    m = rng.normal(size=(4, 4)) + 4 * np.eye(4)
    v1 = linkability.effective_vector({"l": {"A": a, "B": b}}, 4)
    v2 = linkability.effective_vector({"l": {"A": m @ a, "B": b @ np.linalg.inv(m)}}, 4)
    assert np.allclose(v1, v2)


if __name__ == "__main__":
    for k, f in list(globals().items()):
        if k.startswith("test_"):
            f()
            print("ok", k)
