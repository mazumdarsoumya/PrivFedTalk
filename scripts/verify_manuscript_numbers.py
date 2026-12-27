"""Recompute the manuscript's numbers from the released records and compare them with the text of main.tex and supplement.tex.
python scripts/verify_manuscript_numbers.py RESULTS_DIR MAIN_TEX SUPPLEMENT_TEX"""
import csv, itertools, json, re, subprocess, sys, tempfile
from pathlib import Path
import numpy as np
from scipy import stats
R, main, sup = Path(sys.argv[1]), Path(sys.argv[2]).read_text(), Path(sys.argv[3]).read_text(); T = R / 'paper_tables'; H = Path(__file__).resolve().parents[1]; bad = []; n = 0
def ci(d): d = np.asarray(d, float); h = stats.t.ppf(.975, len(d) - 1) * d.std(ddof=1) / len(d) ** .5; return d.mean(), d.mean() - h, d.mean() + h
def eq(name, printed, value, unit=None):
    """printed: the string in the paper. value must round to it."""
    global n; n += 1; s = printed.replace('$', '').replace('\\,', '').replace('+', '').strip(); k = len(s.split('.')[1]) if '.' in s else 0; ok = abs(float(s) - value) <= .5 * 10 ** -k * 1.02 + (unit or 0)
    if not ok: bad.append(name)
    print('ok  ' if ok else 'DIFF', name, s, f'{value:.6g}')
def table(tex, label): b = tex[tex.index('\\label{' + label + '}'):]; b = b[:b.index('\\end{tabular}')]; return [[c.strip() for c in l.rstrip('\\ ').split('&')] for l in b.split('\n') if '&' in l and l.rstrip().endswith('\\\\')]
def nums(s): return re.findall(r'[-+]?\d*\.\d+|[-+]?\d+', s)
C = lambda p: list(csv.DictReader(open(p)))
# Table II (R15), per-speaker rows are released rounded for NMLE and mouth PSNR change
r = C(T / 'r15_per_speaker.csv'); d = [float(x['lora_nmle']) - float(x['frozen_nmle']) for x in r]; t = {x[0].split(' $')[0]: x for x in table(main, 'tab:local_efficacy')}; w = t['NMLE']
eq('R15 frozen NMLE', w[1], np.mean([float(x['frozen_nmle']) for x in r])); eq('R15 adapted NMLE', w[2], np.mean([float(x['lora_nmle']) for x in r]))
for a, b, m in zip([w[3]] + nums(w[4]), ci(d), ('change', 'low', 'high')): eq('R15 NMLE ' + m, a, b)
eq('R15 NMLE improved', w[5].split('/')[0], sum(x < 0 for x in d)); d = [float(x['mouth_psnr_change_db']) for x in r]; w = t['Mouth PSNR (dB)']
for a, b, m in zip([w[3]] + nums(w[4]), ci(d), ('change', 'low', 'high')): eq('R15 PSNR ' + m, a, b)
eq('R15 PSNR improved', w[5].split('/')[0], sum(x > 0 for x in d))
# R16
r = C(T / 'r16_heldout/r16_per_speaker.csv'); f = lambda k: np.array([float(x[k]) for x in r])
for k, s in (('lora_uncalibrated', '4.31'), ('lora_calibrated', '8.51')): assert s in main; eq('R16 margin ' + k, s, f(k).mean())
# Table VII (R9-B) from the per-speaker file
r = C(T / 'r9b_derived/speaker_primary_metrics.csv'); arms = {}
for x in r: arms.setdefault(x['arm'], []).append(x)
key = {'Frozen': 'frozen', 'Local LoRA (ours)': 'local_only', 'FedAvg (effective), shared': 'effective_fedavg', 'ISFA (effective), shared': 'effective_isfa', 'FedAvg (effective) + 64 local': 'effective_fedavg_personal', 'ISFA (effective) + 64 local': 'effective_isfa_personal', 'Centralized, pooled': 'centralized', 'FedAvg (factors), shared': 'factor_fedavg', 'FedProx ($\\mu=0.01$), shared': 'effective_fedprox', '64 local only': 'local64'}
arms.update({x['arm'].replace('lora', 'local_only'): [x] for x in C(T / 'r9b_derived/historical_matched_summary.csv')})
for x in table(main, 'tab:fed'):
    a = key.get(x[0]); a = a if a in arms else None
    if a:
        for c, k in ((2, 'nmle'), (3, 'mouth_psnr_db'), (4, 'sync_margin')): eq(f'R9-B {x[0]} {k}', x[c], np.mean([float(y[k]) for y in arms[a]]))
    elif x[0] != 'Arm': print('skip', x[0])
# R19: all 25 comparisons from the 197 per-clip rows, with the locked statistics
V = {(x['speaker'], x['arm']): x for x in json.loads((T / 'r19_heldout/r19_per_speaker.json').read_text())}; S = ['lora42', 'lora123', 'lora2026']
def sf(d): g = np.random.default_rng(19019); o = abs(d.sum()); c = sum(int((np.abs((2 * g.integers(0, 2, (4000, len(d)), dtype=np.int8) - 1) @ d) >= o - 1e-12 * max(1, o)).sum()) for _ in range(50)); return (c + 1) / 200001
rows = [x for x in table(sup, 'tab:r19p') if len(x) == 11 and x[1] != 'Metric']; M = [('mouth_psnr_db', 1, .2), ('mk', 1, .3), ('nmle', -1, .001), ('sface_query', 1, .005), ('temporal_jitter_error', -1, .0002)]; i = 0; sci = lambda s: float(re.sub(r'\$|\\times10\^\{|\}', lambda m: {'$': '', '\\times10^{': 'e', '}': ''}[m.group()], s))
for c in ('frozen', 'latentsync15', 'wav2lip', 'sadtalker', 'videoretalking'):
    P, Q = [], []
    for k, sg, dl in M:
        sp = sorted(s for s, a in V if a == c and all((s, x) in V for x in S) and V[s, c].get(k) is not None); d = np.array([sg * (np.mean([V[s, x][k] for x in S]) - V[s, c][k]) for s in sp]); P.append(sf(d)); Q.append((*ci(d), dl, len(d)))
    o = np.argsort(P); h = [0.] * 5; m = 0
    for z, j in enumerate(o): m = max(m, min(1, (5 - z) * P[j])); h[j] = m
    for (dm, lo, hi, dl, k), pv, q in zip(Q, P, h):
        x = rows[i]; i += 1; v = 'S' if q < .05 and dm > dl else 'I' if q < .05 and dm < -dl else 'E' if lo >= -dl and hi <= dl else '?'; n += 1
        g = int(x[2]) == k and x[6] == v and abs(sci(x[3]) - pv) <= .05 * pv + .006 * (pv > .1) and abs(sci(x[4]) - q) <= .05 * q + .006 * (q > .1); print('ok  ' if g else 'DIFF', 'R19', c, x[1], x[3], f'{pv:.4g}', x[4], f'{q:.4g}', x[6], v)
        if not g: bad.append('R19 ' + c + x[1])
# R22 statistics rerun with the released script
with tempfile.TemporaryDirectory() as q:
    subprocess.run([sys.executable, H / 'analysis/r22_stats.py', T / 'r22_heldout/r22_rows.json', q + '/r.json'], check=True, capture_output=True); a, b = json.load(open(q + '/r.json')), json.loads((T / 'r22_heldout/r22_result.json').read_text())
    def flat(x, p=''): return {k2: v2 for k, v in x.items() for k2, v2 in (flat(v, p + k + '.') if isinstance(v, dict) else {p + k: v}).items()}
    a, b = flat(a), flat(b); g = a.keys() == b.keys() and all(abs(float(a[k]) - float(b[k])) < 1e-9 for k in a); n += 1; print('ok  ' if g else 'DIFF', 'R22 all', len(a), 'values')
    if not g: bad.append('R22')
# development tables rerun with the released script
with tempfile.TemporaryDirectory() as q:
    subprocess.run([sys.executable, H / 'scripts/reproduce_tables.py', '--results', R, '--out', q], check=True, capture_output=True)
    a, b = C(Path(q) / 'table1_three_seed.csv'), {x['metric']: x for x in C(T / 'table1_three_seed.csv')}
    g = len(a) == len(b) and all(abs(float(x[u]) - float(b[x['metric']][v])) < 1e-6 for x in a for u, v in (('frozen', 'frozen'), ('diff', 'diff_seedmean'), ('lo', 'ci_lo'), ('hi', 'ci_hi'), ('p', 'signflip_p'))); n += 1; print('ok  ' if g else 'DIFF', 'three-seed development table,', 5 * len(a), 'values')
    if not g: bad.append('three seeds')
    N = {'mouth_psnr_db': 'Mouth PSNR (dB)'}; a = {(x['vs'], x['metric']): x for x in C(Path(q) / 'table2_five_arm_contrasts.csv')}; b = [x for x in C(T / 'table2_five_arm_contrasts.csv')]; lab = {x['metric'] for x in b}
    m = {'mouth_psnr_db': [l for l in lab if 'PSNR' in l][0], 'nmle': [l for l in lab if 'NMLE' in l][0]}; h = 0
    for u, l in m.items():
        for x in b:
            if x['metric'] == l: h += 1; y = a[x['comparator'], u]; f = 1 if u == 'mouth_psnr_db' or abs(float(x['lora_minus_comparator'])) < 1 else 1000; g = abs(float(y['diff']) - float(x['lora_minus_comparator'])) <= 6e-5; n += 1; print('ok  ' if g else 'DIFF', 'five-arm', x['comparator'], l, x['lora_minus_comparator']); bad += [] if g else ['five-arm ' + x['comparator'] + l]
print(n - len(bad), 'of', n, 'agree', bad); sys.exit(bool(bad))
