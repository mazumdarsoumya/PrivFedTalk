"""Rebuild the paper's tables from the released per-query metrics (results.zip).

Usage:
    python scripts/reproduce_tables.py --results /path/to/results [--out tables_out]

Runs on CPU in a few seconds. Each speaker contributes the mean of its two
primary queries (query1, query2). Contrasts are paired over 8 speakers with a
paired t 95% confidence interval and the exact two-sided sign-flip p value.
"""
import argparse, itertools, json
from pathlib import Path
import numpy as np
import pandas as pd
from scipy import stats

METRICS = ['mouth_psnr_db', 'mouth_ssim', 'nmle', 'face_psnr_db', 'face_ssim',
           'sface_query', 'lip_corr', 'temporal_jitter_error', 'sync_margin']


def load(results, run):
    d = pd.DataFrame(json.loads((Path(results) / 'runs' / run / 'query_metrics.json').read_text()))
    return d[d['query'].isin(['query1', 'query2'])]


def speaker_means(d, arm, metrics):
    return d[d.arm == arm].groupby('speaker')[metrics].mean()


def contrast(a, b):
    """Paired a - b over speakers: mean, t 95% CI, exact sign-flip p, count a > b."""
    x = (a - b).dropna().to_numpy()
    n = len(x)
    m = x.mean()
    h = stats.t.ppf(0.975, n - 1) * x.std(ddof=1) / np.sqrt(n)
    signs = np.array(list(itertools.product([-1, 1], repeat=n)))
    null = np.abs((signs * x).mean(1))
    p = float((null >= abs(m) - 1e-15).mean())
    return dict(diff=m, lo=m - h, hi=m + h, p=p, n_pos=int((x > 0).sum()), n=n)


def table(rows):
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--results', required=True, help='unzipped results/ folder')
    ap.add_argument('--out', default='tables_out')
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(exist_ok=True)

    # Table I: three seeds, 200-frame window (R7.13 SCORE).
    d = load(a.results, 'R7_13_SCORE_fab60339')
    metrics = [m for m in METRICS if m in d]
    fz = d[d.arm == 'frozen'].groupby('speaker')[metrics].mean()
    lo = d[d.arm == 'lora'].groupby(['seed', 'speaker'])[metrics].mean()
    seedmean = lo.groupby('speaker').mean()
    rows = []
    for m in metrics:
        c = contrast(seedmean[m], fz[m])
        per_seed = [(lo.loc[s][m] - fz[m]).mean() for s in sorted(lo.index.get_level_values(0).unique())]
        rows.append(dict(metric=m, frozen=fz[m].mean(), **c, sd_over_seeds=np.std(per_seed, ddof=1)))
    table(rows).to_csv(out / 'table1_three_seed.csv', index=False)

    # Table II: five arms on the 197-frame window (R8-B SCORE).
    d = load(a.results, 'R8_B_SCORE_7041d7b6')
    m5 = ['mouth_psnr_db', 'mouth_ssim', 'nmle', 'sface_query', 'sync_margin']
    arms = ['frozen', 'lora42', 'sadtalker', 'latentsync15', 'wav2lip']
    S = {k: speaker_means(d, k, m5) for k in arms}
    pd.DataFrame({k: S[k].mean() for k in arms}).T.to_csv(out / 'table2_five_arm_means.csv')
    rows = [dict(vs=k, metric=m, **contrast(S['lora42'][m], S[k][m])) for k in arms[:1] + arms[2:] for m in m5]
    table(rows).to_csv(out / 'table2_five_arm_contrasts.csv', index=False)

    # Table III: ablations (R14 SCORE shards) against frozen and lora42 from R8-B.
    shards = ['R14_SCORE_shard1_71ba3bc5', 'R14_SCORE_shard2_de9fdb22',
              'R14_SCORE_shard3_f080e0db', 'R14_SCORE_shard4_1d40b0a4']
    ab = pd.concat([load(a.results, s) for s in shards])
    m4 = ['mouth_psnr_db', 'nmle', 'sface_query', 'sync_margin']
    rows = []
    for arm in sorted(ab.arm.unique()):
        A = speaker_means(ab, arm, m4)
        for ref, R in [('frozen', S['frozen']), ('ref', speaker_means(ab, 'ref', m4))]:
            if arm == ref:
                continue
            rows += [dict(arm=arm, vs=ref, metric=m, **contrast(A[m], R[m])) for m in m4]
    table(rows).to_csv(out / 'table3_ablation.csv', index=False)

    # LatentSync transfer (R13-A SCORE, seed 42).
    d = load(a.results, 'R13_A_SCORE_seed42_d0fc48a8')
    mm = [m for m in METRICS if m in d]
    A, B = speaker_means(d, 'latentsync15_lora42', mm), speaker_means(d, 'latentsync15', mm)
    table([dict(metric=m, **contrast(A[m], B[m])) for m in mm]).to_csv(out / 'latentsync_transfer.csv', index=False)
    print('written to', out.resolve())


if __name__ == '__main__':
    main()
