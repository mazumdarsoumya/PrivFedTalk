"""Regenerate the data figures of the paper from the CSV/JSON files in results.zip.

Usage: python scripts/make_figures.py --results results --out figures
Figures: fig_r15_heldout.pdf, fig_sync_diagnosis.pdf, fig_sync_heldout.pdf, fig_dp_noise.pdf, fig_linkability.pdf
"""
import argparse
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats
from scipy.optimize import brentq

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from privacy import dp  # noqa: E402

plt.rcParams.update({'font.family': 'serif', 'font.size': 8, 'axes.spines.top': False, 'axes.spines.right': False,
                     'pdf.fonttype': 42, 'savefig.bbox': 'tight'})
BLUE, RED, GREY = '#1f5fa8', '#b2182b', '0.6'
STY = {'frozen': ('MuseTalk 1.5 (frozen)', '0.2', 'o', '--'), 'lora42': ('PrivFedTalk adapter', BLUE, 'o', '-'),
       'latentsync15': ('LatentSync 1.5', '#d6604d', 's', '-'), 'sadtalker': ('SadTalker', '#4d9221', '^', '-'),
       'wav2lip': ('Wav2Lip', '#8073ac', 'D', '-')}


def margin(c, k):
    i = k + 15
    return 0.5 * (c[i - 8] + c[i + 8]) - c[i]


def fig_r15(R, out):
    d = pd.read_csv(R / 'fig_r15_heldout_data.csv').sort_values('nmle_change').reset_index(drop=True)
    y = np.arange(len(d)); w = d.nmle_change > 0
    fig, ax = plt.subplots(1, 2, figsize=(7.16, 4.4), gridspec_kw={'width_ratios': [1.6, 1]})
    for i, r in d.iterrows():
        ax[0].plot([r.frozen_nmle, r.lora_nmle], [i, i], color='0.6', lw=0.8)
    ax[0].scatter(d.frozen_nmle, y, s=12, facecolor='white', edgecolor='0.2', label='Frozen MuseTalk 1.5')
    ax[0].scatter(d.lora_nmle, y, s=12, color=BLUE, label='Personalized (LoRA)')
    ax[0].scatter(d.lora_nmle[w], y[w], s=26, marker='x', color=RED, label='Worse after adaptation')
    ax[0].set_yticks(y); ax[0].set_yticklabels([s[-3:] for s in d.speaker], fontsize=7)
    ax[0].set_ylabel('Held-out speaker'); ax[0].set_xlabel('Normalized mouth-landmark error (lower is better)')
    ax[0].legend(loc='upper center', bbox_to_anchor=(0.5, -0.1), ncol=3, frameon=False)
    x = d.mouth_psnr_change_db; m = x.mean(); h = stats.t.ppf(.975, len(x) - 1) * x.std(ddof=1) / np.sqrt(len(x))
    ax[1].barh(y, x, color=BLUE, height=0.7); ax[1].axvspan(m - h, m + h, color='0.85', zorder=0)
    ax[1].axvline(m, color='0.3', ls='--', lw=0.8); ax[1].set_yticks(y); ax[1].set_yticklabels([])
    ax[1].set_xlabel('Mouth PSNR change (dB)')
    fig.tight_layout(); fig.savefig(out / 'fig_r15_heldout.pdf'); plt.close(fig)


def fig_sync_dev(R, out):
    cur = pd.read_csv(R / 'r8b_sync_interior_curves.csv')
    cols = [f'off{o:+d}' for o in range(-15, 16)]
    cv = pd.read_csv(R / 'fig_sync_diagnosis_panel_c.csv')
    fig, ax = plt.subplots(1, 3, figsize=(7.16, 2.6), gridspec_kw={'width_ratios': [1.25, 1, 1.1]})
    for arm, (lab, c, mk, ls) in STY.items():
        g = cur[cur.arm == arm][cols].to_numpy()
        ax[0].plot(range(-4, 5), [np.mean([margin(r, k) for r in g]) for k in range(-4, 5)], color=c, marker=mk, ms=3, ls=ls, label=lab)
    ax[0].set_xlabel('Applied shift k (frames)'); ax[0].set_ylabel('SyncNet margin')
    spk = sorted(cur.speaker.unique()); sid = {s: i for i, s in enumerate(spk)}; qo = {'query1': -0.15, 'query2': 0, 'cross': 0.15}
    for arm in ['frozen', 'latentsync15']:
        lab, c, mk, ls = STY[arm]; g = cur[cur.arm == arm]
        lags = [max(range(-6, 7), key=lambda k: margin(r, k)) for r in g[cols].to_numpy()]
        ax[1].scatter(lags, [sid[s] + qo[q] for s, q in zip(g.speaker, g['query'])], color=c, marker=mk, s=12, facecolor='white' if arm == 'frozen' else c)
    ax[1].set_yticks(range(len(spk))); ax[1].set_yticklabels([s[-3:] for s in spk]); ax[1].set_xlabel('Best-aligned shift (frames)')
    for arm, dx in [('frozen', -0.1), ('lora42', 0.1)]:
        g = cv[cv.arm == arm]; c = STY[arm][1]
        for _, r in g.iterrows():
            ax[2].plot([dx, 1 + dx], [r.m0, r.mk], color=c, lw=0.6)
    ax[2].axhline(cv[cv.arm == 'latentsync15'].m0.mean(), color=STY['latentsync15'][1], ls=':')
    ax[2].set_xticks([0, 1]); ax[2].set_xticklabels(['Uncalibrated', 'Calibrated'])
    h, l = ax[0].get_legend_handles_labels(); fig.legend(h, l, loc='lower center', ncol=5, frameon=False)
    fig.tight_layout(rect=(0, 0.08, 1, 1)); fig.savefig(out / 'fig_sync_diagnosis.pdf'); plt.close(fig)


def fig_sync_heldout(R, out):
    h = pd.read_csv(R / 'r16_heldout/r16_per_speaker.csv').sort_values('lora_uncalibrated'); y = np.arange(len(h))
    rec = (R / 'r16_heldout/R16_RUN_RECORD.md').read_text()
    fig, ax = plt.subplots(1, 2, figsize=(7.16, 2.5), gridspec_kw={'width_ratios': [2.1, 1]})
    for i, (_, r) in enumerate(h.iterrows()):
        ax[0].plot([i, i], [r.lora_uncalibrated, r.lora_calibrated], color='0.65', lw=0.8)
    ax[0].scatter(y, h.lora_uncalibrated, s=13, facecolor='white', edgecolor=BLUE, label='uncalibrated', zorder=3)
    ax[0].scatter(y, h.lora_calibrated, s=13, color=BLUE, label='calibrated (lag from other query)', zorder=3)
    ax[0].axhline(8.496, color='0.3', ls=':', label='real recordings, mean')  # calibrated (R16 run record)
    ax[0].set_xticks(y); ax[0].set_xticklabels([s[-3:] for s in h.speaker], fontsize=7, rotation=90)
    ax[0].set_xlabel('Held-out speaker'); ax[0].set_ylabel('SyncNet margin'); ax[0].set_title('(a) Timing calibration (R16), n = 28', fontsize=8, loc='left')
    ax[0].set_ylim(-0.5, 14.5); ax[0].legend(loc='upper left', ncol=3, frameon=False, fontsize=7, handletextpad=0.3, columnspacing=1)
    lag_gen = json.loads((R / 'r16_heldout/r16_result.json').read_text())['S6_lag_counts']
    real = {-2: 2, -1: 4, 0: 19, 1: 11, 2: 20}  # from R16_RUN_RECORD.md
    assert 'lag counts of real recordings over 56 queries: -2:2, -1:4, 0:19, +1:11, +2:20' in rec
    ks = np.arange(-3, 4)
    ax[1].bar(ks - 0.18, [lag_gen.get(str(k), 0) for k in ks], width=0.36, color=BLUE, label='MuseTalk 1.5 output')
    ax[1].bar(ks + 0.18, [real.get(k, 0) for k in ks], width=0.36, color=GREY, hatch='///', label='real recording')
    ax[1].set_xticks(ks); ax[1].set_xlabel('Best-aligned shift (frames)'); ax[1].set_ylabel('Queries'); ax[1].set_ylim(0, 28)
    ax[1].set_title('(b) Lag of 56 held-out queries', fontsize=8, loc='left'); ax[1].legend(loc='upper left', frameon=False, fontsize=7)
    fig.tight_layout(); fig.savefig(out / 'fig_sync_heldout.pdf'); plt.close(fig)


def fig_dp(out):
    eps = np.linspace(0.5, 20, 60); D = 64000
    fig, ax = plt.subplots(figsize=(3.5, 2.4))
    s1 = np.array([brentq(lambda s: dp.analytic_gaussian_epsilon(s, 1e-5) - e, 0.05, 1e3) for e in eps])
    ax.plot(eps, s1 * np.sqrt(D), color=RED, label='one local adapter release')
    s3 = np.array([dp.sigma_for_epsilon(e, 3, 1e-5) for e in eps])
    for N, c in [(8, BLUE), (32, '#4d9221'), (1000, '#8073ac')]:
        ax.plot(eps, s3 * np.sqrt(D) / N, color=c, ls='--', label=f'{N} clients, 3 rounds')
    ax.axhline(1, color='0.3', ls=':'); ax.set_yscale('log'); ax.legend(frameon=False, fontsize=6)
    fig.savefig(out / 'fig_dp_noise.pdf'); plt.close(fig)


def fig_link(R, out):
    d = pd.DataFrame(json.loads((R / 'r18_heldout/r18_result.json').read_text())['dp_curve'])
    d['x'] = d.sigma.replace(0, 3e-4); d = d.sort_values('x')
    fig, ax = plt.subplots(figsize=(3.5, 2.4))
    for col, c in [('top1', RED), ('auc', BLUE)]:
        ax.plot(d.x, d[col], color=c, lw=0.8)
        ax.scatter(d.x, d[col], color=c, s=14, facecolor=np.where(d.epsilon.isna(), 'white', c))
    ax.axhline(1 / 32, color=RED, ls=':'); ax.axhline(0.5, color=BLUE, ls=':'); ax.set_xscale('log')
    fig.savefig(out / 'fig_linkability.pdf'); plt.close(fig)


if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('--results', required=True); ap.add_argument('--out', default='figures')
    a = ap.parse_args(); R = Path(a.results) / 'paper_tables'; out = Path(a.out); out.mkdir(exist_ok=True)
    fig_r15(R, out); fig_sync_dev(R, out); fig_sync_heldout(R, out); fig_dp(out); fig_link(R, out)
    print('figures written to', out.resolve())
