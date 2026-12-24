"""R19-A: check of the adjusted p values (Holm over 5 and over 25 tests) and of the common 21-speaker sensitivity analysis.
Post hoc. The locked verdicts come from r19_stats.py and are not changed here.
Usage: python r19_sensitivity.py <r19_primary_pvalues.csv> <r19_common21_verdicts.csv>
Reads both tables, recomputes the Holm columns and the verdicts from p, diff, lo, hi and delta, and reports differences."""
import csv, sys
def holm(p):
    o = sorted(range(len(p)), key=p.__getitem__); q = [0.] * len(p); m = 0.
    for r, i in enumerate(o): m = max(m, (len(p) - r) * p[i]); q[i] = min(1., m)
    return q
def verdict(d, lo, hi, q, dl):
    if q < .05 and d > dl: return 'superior'
    if q < .05 and d < -dl: return 'inferior'
    return 'equivalent' if lo >= -dl and hi <= dl else 'inconclusive'
bad = 0; T = [list(csv.DictReader(open(f))) for f in sys.argv[1:3]]
for R in T:
    f = lambda k: [float(r[k]) for r in R]
    for a in range(0, len(R), 5):
        q = holm(f('p')[a:a + 5])
        for r, x in zip(R[a:a + 5], q):
            v = verdict(*[float(r[k]) for k in ('diff', 'lo', 'hi')], x, float(r['delta']))
            bad += abs(x - float(r['p_holm'])) > 1e-9 or v != r['verdict']
q = holm([float(r['p']) for r in T[0]]); bad += sum(abs(a - float(r['p_holm25'])) > 1e-9 for a, r in zip(q, T[0]))
S = [(r['comparator'], r['metric'], round(x, 4)) for r, x in zip(T[0], q) if r['verdict'] == 'superior']
print('mismatches', bad, '| superior', len(S), '| p<0.05 after Holm over 25:', sum(x < .05 for *_, x in S), '| lost:', [s for s in S if s[2] >= .05])
print('verdicts equal on common cohort:', sum(a['verdict'] == b['verdict'] for a, b in zip(*T)), 'of', len(T[0]))
