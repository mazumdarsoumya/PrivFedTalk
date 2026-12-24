"""R20 statistics from r20_series.json and the R15 SyncNet curves (protocol R20_APERTURE_PROTOCOL.md).

Lag convention (derived from syncnet_python calc_pdist, where video frame i is compared with audio
frame i+k): a best SyncNet offset k means video frame i shows the mouth for audio frame i+k.
For a generated clip with offset k_g and the real clip with offset k_r, generated frame i corresponds
to real frame i + k_g - k_r, so corr(real[t], gen[t+L]) should peak at L = k_r - k_g.

Usage: python r20_stats.py --series r20_series.json --sync-dirs <R15 SCORE dirs> --qualification q.json --out OUT
"""
import argparse
import json
from pathlib import Path

import numpy as np
from scipy import stats

LAGS = range(-6, 7)
SEEDS = ['lora42', 'lora123', 'lora2026']


def margin(c, k):
    i = k + 15
    return 0.5 * (c[i - 8] + c[i + 8]) - c[i]


def sync_lag(c):
    v = [margin(c, k) for k in range(-6, 7)]
    b = max(v)
    return sorted([k for k, x in zip(range(-6, 7), v) if x == b], key=lambda k: (abs(k), k))[0]


def xcorr(a, b, L):
    """Pearson correlation of a[t] and b[t+L] over frames where both exist."""
    a = np.asarray(a, float); b = np.asarray(b, float); n = min(len(a), len(b))
    t = np.arange(max(0, -L), min(n, n - L))
    x, y = a[t], b[t + L]
    ok = np.isfinite(x) & np.isfinite(y)
    if ok.sum() < 50 or np.std(x[ok]) == 0 or np.std(y[ok]) == 0:
        return np.nan
    return float(np.corrcoef(x[ok], y[ok])[0, 1])


def summarize(d, seed=20020, draws=200_000):
    d = np.asarray(d, float); n = len(d); m = d.mean(); h = stats.t.ppf(.975, n - 1) * d.std(ddof=1) / np.sqrt(n)
    rng = np.random.default_rng(seed); s = rng.choice([-1.0, 1.0], size=(draws, n))
    p = (1 + int((np.abs((s * d).mean(1)) >= abs(m) - 1e-12).sum())) / (draws + 1)
    return dict(n=n, mean=float(m), lo=float(m - h), hi=float(m + h), n_pos=int((d > 0).sum()), n_neg=int((d < 0).sum()), p_signflip=p)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--series', required=True); ap.add_argument('--sync-dirs', nargs='+', required=True)
    ap.add_argument('--qualification', required=True); ap.add_argument('--out', required=True)
    a = ap.parse_args(); out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    S = json.loads(Path(a.series).read_text())
    ok = {}
    for r in json.loads(Path(a.qualification).read_text()):
        ok.setdefault(r['speaker'], {})[r['query']] = r['passed']
    keep = sorted(s for s, v in ok.items() if v.get('query1') and v.get('query2'))
    K = {}
    for d in a.sync_dirs:
        for f in Path(d).glob('sync/*_aligned_distances.npz'):
            b = f.name[:-len('_aligned_distances.npz')].split('_'); sp = '_'.join(b[:3]); q = b[3]; arm = '_'.join(b[4:])
            K[(sp, q, arm)] = sync_lag(np.load(f)['interior_curve'])
    other = {'query1': 'query2', 'query2': 'query1'}
    rows, delta, delta_frozen, agree, audio = [], [], [], [], []
    for sp in keep:
        if not all(f'{sp}|{q}' in S for q in other):
            continue
        dl, dfz = [], []
        for q in other:
            rec = S[f'{sp}|{q}']; o = other[q]
            for arm in ['frozen'] + SEEDS:
                Lhat = K[(sp, o, 'real_control')] - K[(sp, o, arm)]  # estimated on the other query
                r0, rL = xcorr(rec['real'], rec[arm], 0), xcorr(rec['real'], rec[arm], Lhat)
                rs = {L: xcorr(rec['real'], rec[arm], L) for L in LAGS}
                Lbest = max(rs, key=lambda L: -np.inf if np.isnan(rs[L]) else rs[L])
                Lpred = K[(sp, q, 'real_control')] - K[(sp, q, arm)]  # same-query SyncNet prediction
                rows.append(dict(speaker=sp, query=q, arm=arm, L_hat=Lhat, r0=r0, r_cal=rL, L_best=Lbest, L_pred_same=Lpred,
                                 audio_r0=xcorr(rec['audio_rms'], rec[arm], 0), audio_real_r0=xcorr(rec['audio_rms'], rec['real'], 0)))
                if arm == 'frozen':
                    dfz.append(rL - r0)
                else:
                    dl.append(rL - r0)
                agree.append(abs(Lbest - Lpred) <= 1)
        delta.append(np.nanmean(dl)); delta_frozen.append(np.nanmean(dfz))
    res = dict(primary_lora_rcal_minus_r0=summarize(delta), S1_frozen=summarize(delta_frozen),
               S2_lag_agreement_within_1_frame=float(np.mean(agree)), n_tracks=len(rows), speakers=len(delta))
    lr = [r for r in rows if r['arm'] != 'frozen']
    res['means'] = dict(lora_r0=float(np.nanmean([r['r0'] for r in lr])), lora_rcal=float(np.nanmean([r['r_cal'] for r in lr])))
    res['decision'] = 'H20 supported' if res['primary_lora_rcal_minus_r0']['lo'] > 0.02 else 'H20 not supported'
    (out / 'r20_result.json').write_text(json.dumps(res, indent=2))
    (out / 'r20_tracks.json').write_text(json.dumps(rows))
    print(json.dumps(res, indent=1))


if __name__ == '__main__':
    main()
