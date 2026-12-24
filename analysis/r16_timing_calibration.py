"""R16: per-speaker audio-visual timing calibration, analysis exactly as locked in
R16_TIMING_CALIBRATION_PROTOCOL.md (SHA-256 215b04a8...e8e9fc).

Usage:
    python analysis/r16_timing_calibration.py --scores DIR [DIR ...] --out OUT \
        [--qualification FILE.json ...] [--arms frozen lora42 lora123 lora2026]

Each DIR is an unzipped scoring archive with sync/<speaker>_<query>_<arm>_aligned_distances.npz.
Qualification files are the scorer's per-query real-control qualification lists
(fields speaker, query, passed). A speaker is included only if both query1 and query2 passed.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

OFF = np.arange(-15, 16)
KS = list(range(-6, 7))


def margin(c, k):
    i = k + 15
    return 0.5 * (c[i - 8] + c[i + 8]) - c[i]


def lag(c):
    v = np.array([margin(c, k) for k in KS])
    best = v.max()
    cands = [k for k, x in zip(KS, v) if x == best]
    return sorted(cands, key=lambda k: (abs(k), k))[0]


def load_curves(dirs):
    rows = []
    for d in dirs:
        for f in Path(d).glob('sync/*_aligned_distances.npz'):
            stem = f.name[:-len('_aligned_distances.npz')]
            parts = stem.split('_')
            qi = next(i for i, p in enumerate(parts) if p in ('query1', 'query2', 'cross'))
            rows.append(dict(speaker='_'.join(parts[:qi]), query=parts[qi], arm='_'.join(parts[qi + 1:]),
                             curve=np.load(f)['interior_curve']))
    return pd.DataFrame(rows)


def per_speaker(df, arm):
    out = {}
    for sp, g in df[df.arm == arm].groupby('speaker'):
        c = {r['query']: r['curve'] for _, r in g.iterrows()}
        if not {'query1', 'query2'} <= set(c):
            continue
        k1, k2 = lag(c['query1']), lag(c['query2'])
        cal = 0.5 * (margin(c['query2'], k1) + margin(c['query1'], k2))
        unc = 0.5 * (margin(c['query1'], 0) + margin(c['query2'], 0))
        orc = 0.5 * sum(max(margin(c[q], k) for k in KS) for q in ('query1', 'query2'))
        out[sp] = dict(calibrated=cal, uncalibrated=unc, oracle=orc, k_query1=k1, k_query2=k2)
    return pd.DataFrame(out).T


def signflip(x, draws=200_000, seed=16016):
    rng = np.random.default_rng(seed)
    obs = abs(x.mean())
    s = rng.choice([-1.0, 1.0], size=(draws, len(x)))
    null = np.abs((s * x).mean(1))
    return (1 + int((null >= obs - 1e-12).sum())) / (draws + 1)


def summarize(d):
    n = len(d)
    h = stats.t.ppf(0.975, n - 1) * d.std(ddof=1) / np.sqrt(n)
    return dict(n=n, mean=d.mean(), lo=d.mean() - h, hi=d.mean() + h, n_pos=int((d > 0).sum()),
                n_neg=int((d < 0).sum()), p_signflip=signflip(d.to_numpy()))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--scores', nargs='+', required=True)
    ap.add_argument('--qualification', nargs='*', default=[])
    ap.add_argument('--frozen', default='frozen')
    ap.add_argument('--lora', nargs='+', default=['lora42', 'lora123', 'lora2026'])
    ap.add_argument('--out', required=True)
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    df = load_curves(a.scores)
    if a.qualification:
        ok = {}
        for f in a.qualification:
            for r in json.loads(Path(f).read_text()):
                ok.setdefault(r['speaker'], {})[r['query']] = bool(r['passed'])
        keep = {s for s, v in ok.items() if v.get('query1') and v.get('query2')}
        df = df[df.speaker.isin(keep)]
    fz = per_speaker(df, a.frozen)
    seeds = {arm: per_speaker(df, arm) for arm in a.lora if (df.arm == arm).any()}
    common = sorted(set(fz.index).intersection(*[set(s.index) for s in seeds.values()]))
    lo = sum(seeds[k].loc[common, ['calibrated', 'uncalibrated', 'oracle']].astype(float) for k in seeds) / len(seeds)
    fz = fz.loc[common]
    res = {
        'primary_lora_calibrated_minus_uncalibrated': summarize(lo.calibrated - lo.uncalibrated),
        'S1_frozen_calibrated_minus_uncalibrated': summarize(fz.calibrated.astype(float) - fz.uncalibrated.astype(float)),
        'S2_lora_cal_minus_frozen_cal': summarize(lo.calibrated - fz.calibrated.astype(float)),
        'S5_lora_calibrated_minus_oracle': summarize(lo.calibrated - lo.oracle),
        'S3_lag_stability': {arm: float((t.k_query1 == t.k_query2).mean()) for arm, t in {**seeds, 'frozen': fz}.items()},
        'S4_lag_agreement_with_frozen': {arm: float((t.loc[common, 'k_query1'] == fz.k_query1).mean()) for arm, t in seeds.items()},
        'S6_lag_counts': pd.Series(np.concatenate([fz.k_query1, fz.k_query2]).astype(int)).value_counts().sort_index().to_dict(),
        'means': dict(lora_uncalibrated=lo.uncalibrated.mean(), lora_calibrated=lo.calibrated.mean(),
                      frozen_uncalibrated=fz.uncalibrated.astype(float).mean(), frozen_calibrated=fz.calibrated.astype(float).mean()),
        'speakers': common,
    }
    p = res['primary_lora_calibrated_minus_uncalibrated']
    res['decision'] = 'H1 supported' if p['lo'] > 1.0 else 'H1 not supported'
    (out / 'r16_result.json').write_text(json.dumps(res, indent=2, default=float))
    pd.concat({'lora_mean_over_seeds': lo, 'frozen': fz}, axis=1).to_csv(out / 'r16_per_speaker.csv')
    print(json.dumps({k: res[k] for k in ('primary_lora_calibrated_minus_uncalibrated', 'means', 'decision')}, indent=1, default=float))


if __name__ == '__main__':
    main()
