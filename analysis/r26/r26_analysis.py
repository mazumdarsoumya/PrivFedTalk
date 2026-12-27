
"""R26 locked analysis. Usage: python r26_analysis.py <this folder>/packages <results folder> <out folder>"""
import sys, json, csv, glob, os
import numpy as np
from pathlib import Path
from scipy import stats
RES, ARC, OUT = map(Path, sys.argv[1:4]); OUT.mkdir(parents=True, exist_ok=True)
LG = list(range(-6, 7)); O = dict(query1='query2', query2='query1'); Q = ('query1', 'query2')
def m(c, k): return .5*(c[k+15-8]+c[k+15+8])-c[k+15]
def lag(c):
    v = [m(c, k) for k in LG]; b = max(v); return sorted([k for k, x in zip(LG, v) if x == b], key=lambda k: (abs(k), k))[0]
C, M, A = {}, {}, {}
for d in sorted(RES.glob('PrivFedTalk_R26_SCORE_shard*')):
    for r in json.load(open(d/'query_metrics.json')): M[r['speaker'], r['query'], r['arm']] = r
    for n, v in json.load(open(d/'sync/interior_curves.json')).items():
        b = n.split('_'); C['_'.join(b[:3]), b[3], '_'.join(b[4:])] = np.array(v)
    for key, rec in json.load(open(d/'aperture_series.json')).items():
        s, q = key.split('|')
        for a, v in rec.items():
            if a.endswith('_yunet'): continue
            v = np.array([np.nan if x is None else x for x in v]); old = A.get((s, q, a))
            if old is not None: assert np.array_equal(old, v, equal_nan=True), (s, q, a)
            A[s, q, a] = v
for r in json.load(open(ARC/'runs/R8_B_SCORE_7041d7b6/query_metrics.json')):
    if r['arm'] in ('frozen', 'lora42') and r['query'] in Q: M[r['speaker'], r['query'], 'arch_'+r['arm']] = r
off = [f'off{k:+d}' for k in range(-15, 16)]
for r in csv.DictReader(open(ARC/'paper_tables/r8b_sync_interior_curves.csv')):
    if r['arm'] in ('frozen', 'lora42') and r['query'] in Q: C[r['speaker'], r['query'], 'arch_'+r['arm']] = np.array([float(r[o]) for o in off])
S = sorted({k[0] for k in M}); assert len(S) == 8
K = {k: lag(c) for k, c in C.items()}
def cal(s, q, a, lagarm=None): return m(C[s, q, a], K[s, O[q], lagarm or a])
def sdr(s, q, a, sign=1):
    sa = 'arch_frozen' if a == 'frozen' else a
    L = sign*(K[s, O[q], 'real_control'] - K[s, O[q], sa]); r, g = A[s, q, 'real_control'], A[s, q, a]
    if L >= 0: r2, g2 = r[:len(r)-L], g[L:]
    else: r2, g2 = r[-L:], g[:len(g)+L]
    ok = ~np.isnan(r2) & ~np.isnan(g2)
    return (g2[ok].std(ddof=1)/r2[ok].std(ddof=1), np.corrcoef(r2[ok], g2[ok])[0, 1], int(ok.sum())) if ok.sum() >= 150 else (np.nan, np.nan, int(ok.sum()))
def ci(d):
    d = np.asarray(d, float); d = d[~np.isnan(d)]; h = stats.t.ppf(.975, len(d)-1)*d.std(ddof=1)/len(d)**.5
    return dict(n=len(d), mean=float(d.mean()), lo=float(d.mean()-h), hi=float(d.mean()+h), pos=int((d > 0).sum()))
def spk(fn, qs=Q): return np.array([np.mean([fn(s, q) for q in qs]) for s in S])
R = {}
print('real lag / gen lag per speaker (q1,q2):'); [print(s[-3:], [K[s, q, 'real_control'] for q in Q], {a: [K[s, q, a] for q in Q] for a in ('ref', 'align', 'range', 'align_range')}) for s in S]
LOSS = ('ref', 'align', 'range', 'align_range')
val = {}
for a in LOSS:
    val[a] = dict(sdr=spk(lambda s, q: sdr(s, q, a)[0]), nmle=spk(lambda s, q: M[s, q, a]['nmle']), margin=spk(lambda s, q: cal(s, q, a)), psnr=spk(lambda s, q: M[s, q, a]['mouth_psnr_db']), sface=spk(lambda s, q: M[s, q, a]['sface_query']), jitter=spk(lambda s, q: M[s, q, a]['temporal_jitter_error']), apcorr=spk(lambda s, q: sdr(s, q, a)[1]))
val['frozen'] = dict(sdr=spk(lambda s, q: sdr(s, q, 'frozen')[0]), nmle=spk(lambda s, q: M[s, q, 'arch_frozen']['nmle']), margin=spk(lambda s, q: cal(s, q, 'arch_frozen')), psnr=spk(lambda s, q: M[s, q, 'arch_frozen']['mouth_psnr_db']), sface=spk(lambda s, q: M[s, q, 'arch_frozen']['sface_query']), jitter=spk(lambda s, q: M[s, q, 'arch_frozen']['temporal_jitter_error']), apcorr=spk(lambda s, q: sdr(s, q, 'frozen')[1]))
R['loss_means'] = {a: {k: float(np.nanmean(v)) for k, v in d.items()} for a, d in val.items()}
print('\nMEANS'); [print(a, {k: round(x, 5) for k, x in d.items()}) for a, d in R['loss_means'].items()]
R['loss_contrasts'] = {}; ok = []
print('\nARM - REF')
for a in LOSS[1:]:
    c = {k: ci(val[a][k]-val['ref'][k]) for k in val[a]}; R['loss_contrasts'][a] = c
    t = [c['sdr']['lo'] > 0, c['nmle']['hi'] <= .0005, c['margin']['mean'] >= -.25]; c['criteria'] = t; c['qualifies'] = all(t); ok += [a] if all(t) else []
    print(a, 'criteria', t); [print('   ', k, c[k]['n'], *(round(c[k][x], 5) for x in ('mean', 'lo', 'hi')), c[k]['pos']) for k in val[a]]
R['selected'] = min(ok, key=lambda a: abs(R['loss_means'][a]['sdr']-1)) if ok else None
print('SELECTED', R['selected'])
R['ref_minus_frozen'] = {k: ci(val['ref'][k]-val['frozen'][k]) for k in val['ref']}
print('\nREF - FROZEN', {k: [round(v[x], 4) for x in ('mean', 'lo', 'hi')] for k, v in R['ref_minus_frozen'].items()})
print('\nsign check of the shift: aperture correlation with +L and -L', [round(float(np.nanmean([sdr(s, q, a, g)[1] for s in S for q in Q for a in LOSS])), 3) for g in (1, -1)], 'min overlap', min(sdr(s, q, a)[2] for s in S for q in Q for a in LOSS))
print('SD ratio with -L', {a: round(float(np.nanmean([sdr(s, q, a, -1)[0] for s in S for q in Q])), 4) for a in LOSS})
q1 = ('query1',); NO = ['dp_clip', 'dp_s0001', 'dp_s001', 'dp_s003', 'dp_eps128', 'dp_eps16']; SG = [0, .001, .01, .03, .081, .344]
def nv(a):
    lm = None if a == 'arch_frozen' else 'ref'
    return dict(psnr=spk(lambda s, q: M[s, q, a]['mouth_psnr_db'], q1), nmle=spk(lambda s, q: M[s, q, a]['nmle'] if M[s, q, a]['nmle'] is not None else np.nan, q1), margin=spk(lambda s, q: cal(s, q, a, lm), q1), sface=spk(lambda s, q: M[s, q, a]['sface_query'] if M[s, q, a]['sface_query'] is not None else np.nan, q1))
N = {a: nv(a) for a in NO+['ref', 'arch_frozen']}; R['noise'] = {}
print('\nNOISE (query1)')
for a, sg in zip(NO+['ref', 'arch_frozen'], SG+[None, None]):
    e = dict(sigma=sg, means={k: float(np.nanmean(v)) for k, v in N[a].items()}, vs_frozen={k: ci(N[a][k]-N['arch_frozen'][k]) for k in N[a]} if a != 'arch_frozen' else None, vs_clip={k: ci(N[a][k]-N['dp_clip'][k]) for k in N[a]} if a not in ('dp_clip',) else None,
             nmle_valid_frames=int(min(M[s, 'query1', a]['nmle_valid_frames'] for s in S)), clips_below_197=int(sum(M[s, 'query1', a]['nmle_valid_frames'] < 197 for s in S)))
    if a in NO: e['aperture_nan_frames'] = int(sum(np.isnan(A[s, 'query1', a]).sum() for s in S))
    R['noise'][a] = e; print(a, sg, {k: round(v, 4) for k, v in e['means'].items()}, 'min valid', e['nmle_valid_frames'], 'clips<197', e['clips_below_197'], 'ap nan', e.get('aperture_nan_frames'))
    for nm in ('vs_frozen', 'vs_clip'):
        if e[nm]: print('    ', nm, {k: [round(v[x], 4) for x in ('mean', 'lo', 'hi')] for k, v in e[nm].items()})
print('\nREF of R26 against the archived seed-42 scores'); 
for k, f in (('psnr', 'mouth_psnr_db'), ('nmle', 'nmle'), ('sface', 'sface_query')):
    d = [M[s, q, 'ref'][f]-M[s, q, 'arch_lora42'][f] for s in S for q in Q]; print(k, 'max abs diff', max(map(abs, d)))
d = [cal(s, q, 'ref')-cal(s, q, 'arch_lora42') for s in S for q in Q]; print('margin max abs diff', max(map(abs, d)))
json.dump(R, open(OUT/'r26_analysis.json', 'w'), indent=1)
with open(OUT/'r26_loss_arms_per_speaker.csv', 'w') as f:
    f.write('arm,speaker,'+','.join(val['ref'])+'\n'); [f.write(f'{a},{s},'+','.join(f'{val[a][k][i]:.6f}' for k in val[a])+'\n') for a in val for i, s in enumerate(S)]
with open(OUT/'r26_noise_per_speaker.csv', 'w') as f:
    f.write('arm,speaker,psnr,nmle,margin,sface\n'); [f.write(f'{a},{s},'+','.join(f'{N[a][k][i]:.6f}' for k in N[a])+'\n') for a in N for i, s in enumerate(S)]
