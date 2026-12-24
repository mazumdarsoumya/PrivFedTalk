"""Metric sanity checks: identical inputs, known perturbations, invariances. python tests/test_metrics.py"""
import ast, sys
from pathlib import Path
import numpy as np
S = Path(__file__).resolve().parents[1] / 'src'
sys.path.insert(0, str(S / 'common')); import metric_definitions as m
# the pixel metric and the landmark error of the locked scorer are taken from its source, not retyped
src = (S / 'common/historical_r7/r723_extension.py').read_text(); from skimage.metrics import structural_similarity
exec(compile(ast.Module(body=[n for n in ast.parse(src).body if isinstance(n, ast.FunctionDef) and n.name in ('metric', 'similarity', 'geom_error')], type_ignores=[]), 'r723', 'exec')); IDX = m.IDX
R = np.random.default_rng(0); ok = []
def t(name, got, want, tol=1e-6): p = abs(got - want) <= tol; ok.append(p); print(('pass' if p else 'FAIL'), name, f'got {got:.6g} expected {want:.6g}')
f = R.uniform(150, 350, (68, 2)); f[27:36] = [[250, 180 + 5 * i] for i in range(9)]; f[36:42] = [200, 190] + R.normal(0, 4, (6, 2)); f[42:48] = [300, 190] + R.normal(0, 4, (6, 2)); eye = np.linalg.norm(f[36:42].mean(0) - f[42:48].mean(0))
for n, g in (('scorer', geom_error), ('module', m.nmle)):
    t(f'NMLE identical input ({n})', g(f, f), 0, 1e-5)
    c, s = np.cos(.1), np.sin(.1); t(f'NMLE unchanged by rotation, scale and shift ({n})', g((f @ np.array([[c, -s], [s, c]])) * 1.1 + [9, -4], f), 0, 1e-4)
    q = f.copy(); q[48:68] += [3, 4]; t(f'NMLE of a 5 px mouth shift = 5 / eye distance ({n})', g(q, f), 5 / eye, 1e-5)
x = R.integers(20, 200, (64, 64, 3)).astype(np.uint8); r = metric(x, x); t('MSE identical images', r['mse'], 0); t('SSIM identical images', r['ssim'], 1)
t('PSNR of a uniform offset of 10 levels', metric(x + 10, x)['psnr_db'], 20 * np.log10(25.5)); a, b = (metric(np.clip(x + R.normal(0, s, x.shape), 0, 255).astype(np.uint8), x)['psnr_db'] for s in (5, 20)); t('PSNR falls with more noise', float(a > b), 1)
p = np.repeat(R.normal(0, 1, (1, 20, 2)), 200, 0); T = np.arange(200)[:, None, None]; t('Jitter of a still mouth', m.jitter(p), 0); t('Jitter of constant velocity', m.jitter(p + .3 * T), 0, 1e-9); t('Jitter of constant acceleration 2a', m.jitter(p + np.array([.01, 0]) * T ** 2), .02, 1e-9)
v = R.normal(0, 1, 200); t('Lip correlation with itself', m.corr(v, v), 1); t('Lip correlation with its negative', m.corr(v, -v), -1)
k = np.arange(-15, 16); d = lambda c: np.repeat((10 - 6 * np.exp(-((k - c) / 1.5) ** 2))[None], 195, 0)
g = lambda D, l: (D[:, 15 + l - 8].mean() + D[:, 15 + l + 8].mean()) / 2 - D[:, 15 + l].mean(); t('SyncNet margin peaks at the true lag', max(range(-6, 7), key=lambda l: g(d(2), l)), 2); t('SyncNet margin of a flat distance curve', g(np.full((195, 31), 9.), 0), 0)
print(sum(ok), 'of', len(ok), 'passed'); sys.exit(not all(ok))
