"""R22 statistics from r22_rows.json (protocol R22_PROTOCOL.md)."""
import json, sys, collections, numpy as np
from scipy import stats
R = json.load(open(sys.argv[1])); SE = ['lora42', 'lora123', 'lora2026']; sp = sorted({r['speaker'] for r in R})
def summ(d):
    d = np.asarray(d, float); d = d[np.isfinite(d)]; n = len(d); h = stats.t.ppf(.975, n-1) * d.std(ddof=1) / n**.5
    g = np.random.default_rng(22022).choice([-1., 1.], size=(200000, n)); return dict(n=n, mean=float(d.mean()), lo=float(d.mean()-h), hi=float(d.mean()+h), pos=int((d > 0).sum()), neg=int((d < 0).sum()), p=float((1 + (np.abs((g*d).mean(1)) >= abs(d.mean())-1e-12).sum()) / 200001))
def val(s, arm, f):
    a = SE if arm == 'lora' else [arm]; x = [r['arms'][m].get(f) for r in R if r['speaker'] == s for m in a]; x = [v for v in x if v is not None]; return np.mean(x) if x else np.nan
def col(arm, f): return np.array([val(s, arm, f) for s in sp])
o = {}
o['A_gate_real_calibrated'] = summ(col('real_control', 'Vc')); o['A_gate_passed'] = o['A_gate_real_calibrated']['lo'] > 0
o['A_primary_lora_cal_minus_uncal'] = summ(col('lora', 'Vc') - col('lora', 'V0')); o['A_supported'] = bool(o['A_gate_passed'] and o['A_primary_lora_cal_minus_uncal']['lo'] > 0)
o['A_frozen_cal_minus_uncal'] = summ(col('frozen', 'Vc') - col('frozen', 'V0')); o['A_lora_minus_frozen_cal'] = summ(col('lora', 'Vc') - col('frozen', 'Vc')); o['A_real_minus_lora_cal'] = summ(col('real_control', 'Vc') - col('lora', 'Vc'))
for a in ('real_control', 'frozen', 'lora'):
    for f in ('V0', 'Vc', 'O0', 'Oc'): o[f'level_{a}_{f}'] = summ(col(a, f))
o['open_lora_cal_minus_uncal'] = summ(col('lora', 'Oc') - col('lora', 'O0'))
for m in ('psnr', 'nmle'):
    c = {(p, t): col(p, f'{m}_{t}') for p in ('frozen', 'lora') for t in 'uc'}
    for k, v in c.items(): o[f'B_{m}_{k[0]}_{k[1]}'] = float(np.nanmean(v))
    o[f'B_{m}_personalization_uncal'] = summ(c['lora','u']-c['frozen','u']); o[f'B_{m}_personalization_cal'] = summ(c['lora','c']-c['frozen','c'])
    o[f'B_{m}_calibration_frozen'] = summ(c['frozen','c']-c['frozen','u']); o[f'B_{m}_calibration_lora'] = summ(c['lora','c']-c['lora','u']); o[f'B_{m}_interaction'] = summ(c['lora','c']-c['lora','u']-c['frozen','c']+c['frozen','u'])
o['events'] = dict(clips=len(R), bilabial=sum(r['n_bilabial'] for r in R), open=sum(r['n_open'] for r in R))
json.dump(o, open(sys.argv[2], 'w'), indent=1)
for k, v in o.items(): print(k, {a: (round(b, 5) if isinstance(b, float) else b) for a, b in v.items()} if isinstance(v, dict) else v)
