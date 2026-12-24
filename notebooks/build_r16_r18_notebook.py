"""Builds PrivFedTalk_R16_R18_CPU_Audit.ipynb: a CPU-only Kaggle notebook that
(1) runs the locked R16 timing-calibration analysis on the R15 SyncNet arrays, and
(2) runs the R18 adapter linkability and DP audit on the 96 private R15 adapters.
Nothing private leaves Kaggle: the notebook writes only aggregate JSON/CSV.
"""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
src = {p: (ROOT / p).read_text() for p in [
    'privacy/dp.py', 'privacy/linkability.py', 'analysis/r16_timing_calibration.py']}

setup = f'''import os, sys, json, re, glob, hashlib, subprocess
from pathlib import Path
W = Path('/kaggle/working/pft'); (W/'privacy').mkdir(parents=True, exist_ok=True); (W/'analysis').mkdir(exist_ok=True)
(W/'privacy/__init__.py').write_text('')
FILES = {json.dumps(src)}
for k, v in FILES.items(): (W/k).write_text(v)
sys.path.insert(0, str(W))
for k in FILES: print(k, hashlib.sha256((W/k).read_bytes()).hexdigest()[:16])
'''

r16 = r'''# R16: locked analysis (protocol SHA-256 215b04a84586eee35ef97c29f2974a4a59b7fe9bc4a8a04a55f98125e4b8e9fc)
syncdirs = sorted({str(Path(p).parent.parent) for p in glob.glob('/kaggle/input/**/sync/HDTF_CONFIRM_*_aligned_distances.npz', recursive=True)})
qual = sorted(glob.glob('/kaggle/input/**/media_amendment/v12_qualification.json', recursive=True))
print('score dirs:', len(syncdirs)); print('qualification files:', len(qual))
n = len(glob.glob('/kaggle/input/**/sync/HDTF_CONFIRM_*_aligned_distances.npz', recursive=True)); print('aligned arrays:', n)
cmd = [sys.executable, str(W/'analysis/r16_timing_calibration.py'), '--scores', *syncdirs, '--out', '/kaggle/working/R16_RESULT']
if qual: cmd += ['--qualification', *qual]
print(subprocess.run(cmd, capture_output=True, text=True).stdout[-4000:])
'''

r18 = r'''# R18: adapter linkability and DP audit (exploratory; protocol in R18_PRIVACY_AUDIT_PROTOCOL.md)
import numpy as np, torch
from privacy import linkability, dp
from scipy.optimize import brentq
cands = [p for p in glob.glob('/kaggle/input/**/*', recursive=True) if p.endswith(('.pt', '.pth', '.safetensors'))]
def load(p):
    if p.endswith('.safetensors'):
        from safetensors.torch import load_file; return load_file(p)
    o = torch.load(p, map_location='cpu', weights_only=False)
    return o.get('state_dict', o) if isinstance(o, dict) else o
def pairs(sd):
    """Find (A, B) LoRA pairs by key suffix; returns {prefix: {'A':..., 'B':...}}."""
    out = {}
    for k, v in sd.items():
        if not torch.is_tensor(v) or v.ndim != 2: continue
        m = re.match(r'(.*?)[._](lora_)?(A|B|down|up)(\.weight)?$', k)
        if not m: continue
        role = {'A': 'A', 'down': 'A', 'B': 'B', 'up': 'B'}[m.group(3)]
        out.setdefault(m.group(1), {})[role] = v.double().numpy()
    return {k: v for k, v in out.items() if set(v) == {'A', 'B'}}
vec, bad = {}, []
for p in cands:
    sp = re.search(r'HDTF_CONFIRM_\d{3}', p); sd_ = re.search(r'(?:seed|lora)[_-]?(42|123|2026)(?!\d)', p)
    if not (sp and sd_): continue
    try:
        pr = pairs(load(p))
    except Exception as e:
        bad.append((p, repr(e)[:80])); continue
    if len(pr) != 10:
        bad.append((p, f'{len(pr)} A/B pairs')); continue
    r = next(iter(pr.values()))['A'].shape[0]
    vec[(sp.group(0), int(sd_.group(1)))] = linkability.effective_vector(pr, r)
print('adapters loaded:', len(vec), 'skipped:', len(bad)); print(bad[:5])
spk = sorted({k[0] for k in vec}); seeds = [42, 123, 2026]
full = [s for s in spk if all((s, k) in vec for k in seeds)]
vec = {k: v for k, v in vec.items() if k[0] in full}
norms = np.array([np.linalg.norm(v) for v in vec.values()])
res = dict(n_speakers=len(full), norm_median=float(np.median(norms)), norm_max=float(norms.max()), clean=linkability.audit(vec, seeds))
C = float(np.median(norms))  # clip at the median adapter norm (fixed rule)
rng = np.random.default_rng(18018); curve = []
for eps in [0.5, 1, 2, 4, 8, 16, 32, 64, 128]:
    s = brentq(lambda x: dp.analytic_gaussian_epsilon(x, 1e-5) - eps, 0.02, 1e4)
    a = linkability.audit(vec, seeds, clip_c=C, sigma=s, rng=rng)
    curve.append(dict(epsilon=eps, sigma=s, **a))
for s in [0.0, 1e-3, 3e-3, 1e-2, 3e-2, 0.1, 0.3]:  # noise below any meaningful epsilon, to locate where linkability breaks
    curve.append(dict(epsilon=None, sigma=s, **linkability.audit(vec, seeds, clip_c=C, sigma=s, rng=rng)))
res['dp_curve'] = curve
Path('/kaggle/working/R18_RESULT').mkdir(exist_ok=True)
Path('/kaggle/working/R18_RESULT/r18_result.json').write_text(json.dumps(res, indent=2))
print(json.dumps({k: res[k] for k in ('n_speakers', 'norm_median', 'clean')}, indent=1))
for c in curve: print(c['epsilon'], round(c['sigma'], 4), round(c['top1'], 3), round(c['auc'], 3))
'''

nb = {'nbformat': 4, 'nbformat_minor': 5, 'metadata': {'kernelspec': {'name': 'python3', 'display_name': 'Python 3', 'language': 'python'}},
      'cells': [
          {'cell_type': 'markdown', 'metadata': {}, 'source': '# PrivFedTalk R16 + R18 CPU audit\nAttach: the four R15 SCORE outputs (sync folders) and the R15 GEN private adapter outputs. CPU only. Writes aggregate JSON/CSV to /kaggle/working.'},
          {'cell_type': 'code', 'metadata': {}, 'execution_count': None, 'outputs': [], 'source': setup},
          {'cell_type': 'code', 'metadata': {}, 'execution_count': None, 'outputs': [], 'source': r16},
          {'cell_type': 'code', 'metadata': {}, 'execution_count': None, 'outputs': [], 'source': r18},
      ]}
out = ROOT / 'notebooks/PrivFedTalk_R16_R18_CPU_Audit.ipynb'
out.write_text(json.dumps(nb, indent=1))
print(out, out.stat().st_size)
