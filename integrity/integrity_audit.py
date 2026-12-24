"""Model and evaluation integrity audit (CPU). See INTEGRITY_AUDIT_PLAN.md for the checks and pass rules.
python integrity_audit.py --models DIR --musetalk REPO --package DIR [--cohort private_cohort.csv --media-root DIR] --out DIR
--package holds adapter_plan.json, model_hashes.json and r723_extension.py of the training run."""
import argparse, ast, csv, glob, hashlib, io, json, math, os, subprocess, sys, tempfile, time, zipfile
from pathlib import Path
import cv2, numpy as np, torch
from torch import nn
from torch.nn import functional as F
ap = argparse.ArgumentParser()
for x in ('models', 'musetalk', 'package', 'out'): ap.add_argument('--' + x, required=True)
ap.add_argument('--cohort'); ap.add_argument('--media-root'); a = ap.parse_args()
out = Path(a.out); out.mkdir(parents=True, exist_ok=True); M = Path(a.models); P = Path(a.package); sys.path.insert(0, a.musetalk)
torch.set_num_threads(os.cpu_count()); DEV, DT, SEED = torch.device('cpu'), torch.float32, 42; R = {}
def put(k, **v): R[k] = v; (out / 'integrity_result.json').write_text(json.dumps(R, indent=1)); print(k, json.dumps({x: y for x, y in v.items() if x not in ('rows', 'per_adapter')})[:900], flush=True)
def sha(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for b in iter(lambda: f.read(1 << 22), b''): h.update(b)
    return h.hexdigest()
# 1. weights
exp = json.loads((P / 'model_hashes.json').read_text())['hashes']; W = {n: sha(M / n) for n in ('musetalkV15/unet.pth', 'musetalkV15/musetalk.json')}
put('1_weights', files=W, recorded={n: exp[n] for n in W}, passed=all(exp[n] == h for n, h in W.items()))
# 2. loading, through the pinned MuseTalk class
from musetalk.models.unet import UNet, PositionalEncoding
from diffusers import UNet2DConditionModel
import diffusers, functools
_load = torch.load; torch.load = functools.partial(_load, mmap=True, weights_only=True)  # memory only: the file is mapped, not copied
cfg = json.loads((M / 'musetalkV15/musetalk.json').read_text()); torch.manual_seed(1234)
raw = UNet2DConditionModel(**cfg); sd = torch.load(M / 'musetalkV15/unet.pth', map_location='cpu')
unloaded_equal = sum(torch.equal(v, sd[k]) for k, v in raw.state_dict().items() if k in sd)
rep = raw.load_state_dict(sd, strict=False); del raw
unet = UNet(str(M / 'musetalkV15/musetalk.json'), str(M / 'musetalkV15/unet.pth'), device=DEV).model.eval().requires_grad_(False)
eq = sum(torch.equal(v, sd[k]) for k, v in unet.state_dict().items()); n = len(sd)
commit = subprocess.run(['git', '-C', a.musetalk, 'rev-parse', 'HEAD'], capture_output=True, text=True).stdout.strip()
put('2_loading', musetalk_commit=commit, diffusers=diffusers.__version__, torch=torch.__version__, tensors_in_file=n, parameters=sum(p.numel() for p in unet.parameters()), missing_keys=list(rep.missing_keys), unexpected_keys=list(rep.unexpected_keys),
    tensors_equal_to_file_after_loading=eq, tensors_equal_to_file_without_loading=unloaded_equal, passed=not rep.missing_keys and not rep.unexpected_keys and eq == n and unloaded_equal < n)
del sd
torch.load = _load
base = list(unet.named_parameters())
def digest():
    h = hashlib.sha256()
    for k, p in sorted(base, key=lambda t: t[0]): h.update(k.encode()); h.update(p.detach().numpy().tobytes())
    return h.hexdigest()
base_params = [p for _, p in base]; versions = [p._version for p in base_params]
# archived adapter code, taken from the training source by AST and not retyped
src = (P / 'r723_extension.py').read_text(); need = {'Adapter', 'install', 'remove', 'capture', 'load_adapters', 'loss_fn'}
exec(compile(ast.Module(body=[x for x in ast.parse(src).body if isinstance(x, (ast.FunctionDef, ast.ClassDef)) and x.name in need], type_ignores=[]), 'r723_extension.py', 'exec'))
arm = json.loads((P / 'adapter_plan.json').read_text())[1]; mask = torch.zeros((1, 1, 32, 32)); mask[:, :, 16:, :] = 1
def prediction(z, c, u=None): return (u or unet)(z, torch.zeros(1, dtype=torch.long), encoder_hidden_states=c).sample
def init_A(name, seed, k, r): return torch.empty(r, k).uniform_(-1 / math.sqrt(k), 1 / math.sqrt(k), generator=torch.Generator().manual_seed(seed + int(hashlib.sha256(name.encode()).hexdigest()[:8], 16)))
# inputs: real clips if attached, else fixed random tensors (checks 1 to 4, 6 and 7 only)
real = bool(a.cohort); D = {}; ARCH = {}
class Dir:
    def __init__(s, p): s.p = Path(p)
    def read(s, n): return (s.p / n).read_bytes()
if real:
    for f in glob.glob(os.path.join(a.media_root, '**', 'renders', 'HDTF_CONFIRM_*', 'query1', 'frozen.mkv'), recursive=True): ARCH.setdefault(Path(f).parts[-3], Dir(Path(f).parents[3]))
    for p in glob.glob(os.path.join(a.media_root, '**', '*PRIVATE_MEDIA*'), recursive=True):
        if os.path.isfile(p) and zipfile.is_zipfile(p):
            z = zipfile.ZipFile(p); [ARCH.setdefault(m.split('/')[1], z) for m in z.namelist() if m.startswith('renders/HDTF_CONFIRM') and m.endswith('/query1/frozen.mkv')]
    print('archives cover', len(ARCH), 'speakers', flush=True)
    from musetalk.models.vae import VAE
    from musetalk.utils.audio_processor import AudioProcessor
    from transformers import WhisperModel
    vae = VAE(str(M / 'sd-vae')); whisper = WhisperModel.from_pretrained(str(M / 'whisper')).eval().requires_grad_(False); proc = AudioProcessor(str(M / 'whisper')); pe = PositionalEncoding(d_model=384); vae.vae.requires_grad_(False)
    put('0_other_weights', vae=sha(M / 'sd-vae/diffusion_pytorch_model.bin'), whisper=sha(M / 'whisper/pytorch_model.bin'), passed=sha(M / 'sd-vae/diffusion_pytorch_model.bin') == exp['sd-vae/diffusion_pytorch_model.bin'] and sha(M / 'whisper/pytorch_model.bin') == exp['whisper/pytorch_model.bin'])
    def crop(im, b): return cv2.resize(im[b[1]:b[3], b[0]:b[2]], (256, 256), interpolation=cv2.INTER_LANCZOS4)
    rows = {r['speaker_pseudonym'] if 'speaker_pseudonym' in r else r['speaker']: r for r in csv.DictReader(open(a.cohort))}
    for s in ('001', '011', '021', '031'):
        sp = 'HDTF_CONFIRM_' + s; r = next(v for k, v in rows.items() if k.endswith(s)); v = r['source_path']
        if not os.path.exists(v): v = glob.glob(os.path.join(a.media_root, '**', os.path.basename(v)), recursive=True)[0]
        T = Path(tempfile.mkdtemp()); e = int(r['enrollment_start_frame']); q = int(r['query1_start_frame']) * 640; ff = ['ffmpeg', '-nostdin', '-y', '-v', 'error']
        vf = f'fps=25:start_time=0,trim=start_frame={e}:end_frame={e+50},setpts=PTS-STARTPTS,scale=512:512:force_original_aspect_ratio=decrease:flags=lanczos,pad=512:512:(ow-iw)/2:(oh-ih)/2:black,setsar=1'
        subprocess.run(ff + ['-copyts', '-i', v, '-map', '0:v:0', '-an', '-vf', vf, '-frames:v', '50', '-fps_mode', 'passthrough', '-c:v', 'ffv1', '-pix_fmt', 'bgr0', T / 'e.mkv'], check=True)
        subprocess.run(ff + ['-i', T / 'e.mkv', '-vf', 'select=eq(n\\,25)', '-frames:v', '1', T / 'ref.png'], check=True)
        subprocess.run(ff + ['-copyts', '-i', v, '-map', '0:a:0', '-vn', '-af', f'aresample=16000:async=0,atrim=start_sample={q}:end_sample={q+128000},asetpts=N/SR/TB', '-ac', '1', '-ar', '16000', '-c:a', 'pcm_s16le', T / 'a.wav'], check=True)
        g = next(x for x in json.loads(ARCH[sp].read('reference_geometry.json')) if x['speaker'] == sp); ref = cv2.imread(str(T / 'ref.png')); torch.manual_seed(1234)
        with torch.no_grad():
            f, m = proc.get_audio_feature(str(T / 'a.wav')); c = pe(proc.get_whisper_chunk(f, DEV, DT, whisper, m, fps=25, audio_padding_length_left=2, audio_padding_length_right=2)); z = vae.get_latents_for_unet(crop(ref, g['box']))
            y = vae.vae.encode(vae.preprocess_img(crop(ref, g['box']))).latent_dist.mode() * vae.scaling_factor
        D[sp] = dict(z=z, c=c, box=g['box'], y=y, ref_ok=sha(T / 'ref.png') == g['reference_sha256'])
        print(sp, 'reference frame matches the training record', D[sp]['ref_ok'], 'prompts', len(c), flush=True)
    S0 = 'HDTF_CONFIRM_001'; Z, C, Y = D[S0]['z'], D[S0]['c'][100:101], D[S0]['y']
else:
    g = torch.Generator().manual_seed(0); Z, C, Y = torch.randn(1, 8, 32, 32, generator=g), torch.randn(1, 50, 384, generator=g), torch.randn(1, 4, 32, 32, generator=g)
# 3, 4 and the zero-adapter part of 7
d0 = digest()
with torch.no_grad(): P0 = prediction(Z, C)
H = install(arm)
with torch.no_grad(): zero_same = torch.equal(prediction(Z, C), P0)
par = [p for p in unet.parameters() if p.requires_grad]; start = capture(H); opt = torch.optim.AdamW(par, lr=1e-4, betas=(.9, .999), eps=1e-8, weight_decay=0); L = []
for i in range(3):
    opt.zero_grad(set_to_none=True); l = loss_fn(prediction(Z, C), Y); l.backward(); L.append(float(l))
    if i == 0: gB = [float(h[3].B.grad.norm()) for h in H.values()]; gA = [float(h[3].A.grad.norm()) for h in H.values()]
    torch.nn.utils.clip_grad_norm_(par, 1.0); opt.step()
end = capture(H); leaked = sum(p.grad is not None for p in base_params); remove(H); d1 = digest()
put('3_frozen_backbone', digest_before=d0, digest_after=d1, backbone_tensors_with_gradient=leaked, passed=d0 == d1 and leaked == 0)
put('4_adapter_training', trainable_parameters=sum(p.numel() for p in par), layers=len(H), loss=L, min_grad_B_update1=min(gB), max_grad_A_update1=max(gA), min_change_A=min(float((end[k]['A'] - start[k]['A']).abs().max()) for k in end), min_change_B=min(float((end[k]['B'] - start[k]['B']).abs().max()) for k in end),
    passed=min(gB) > 0 and max(gA) == 0 and all(not torch.equal(end[k][m], start[k][m]) for k in end for m in 'AB'))
# 5. archived adapters
def load(sp, seed): return torch.load(io.BytesIO(ARCH[sp].read(f'checkpoints/{sp}_seed{seed}.pt')), map_location='cpu', weights_only=True)
if real:
    A = []
    for sp in sorted(ARCH):
        for sd_ in (42, 123, 2026):
            k = load(sp, sd_); s = k['state']; near = {t: float(torch.stack([(v['A'] - init_A(n_, t, v['A'].shape[1], 4)).norm() for n_, v in s.items()]).norm()) for t in (42, 123, 2026)}
            A.append(dict(speaker=sp, seed=sd_, updates=k['updates'], values=sum(v[m].numel() for v in s.values() for m in 'AB'), layers=len(s), finite=all(bool(torch.isfinite(v[m]).all()) for v in s.values() for m in 'AB'), min_layer_norm_B=min(float(v['B'].norm()) for v in s.values()), distance_to_initial_A=near))
    good = [x['layers'] == 10 and x['values'] == 64000 and x['updates'] == 256 and x['finite'] and x['min_layer_norm_B'] > 0 and min(x['distance_to_initial_A'], key=x['distance_to_initial_A'].get) == x['seed'] for x in A]
    put('5_archived_adapters', adapters=len(A), passing=sum(good), smallest_layer_norm_B=min(x['min_layer_norm_B'] for x in A), per_adapter=A, passed=len(A) == 96 and all(good))
    trained = load(S0, 42)['state']
else: trained = {k: dict(A=v['A'], B=torch.randn(v['B'].shape, generator=g) * .02) for k, v in end.items()}
# 6. merged and unmerged, 7. functional sensitivity
H = install(arm); load_adapters(H, trained)
with torch.no_grad(): PU = prediction(Z, C)
remove(H)
def merge(u, s, sign):
    with torch.no_grad():
        for k, v in s.items(): u.get_submodule(k).weight.add_(sign * (v['B'] @ v['A']) / arm['rank'])
keep = {k: unet.get_submodule(k).weight.detach().clone() for k in trained}; merge(unet, trained, 1)
with torch.no_grad(): PM = prediction(Z, C)
for k, v in keep.items(): unet.get_submodule(k).weight.data.copy_(v)
versions = [p._version for p in base_params]; d2 = digest(); md = float((PM - PU).abs().max())
put('6_merging', max_abs_difference=md, max_abs_prediction=float(PU.abs().max()), adapter_effect_max=float((PU - P0).abs().max()), backbone_restored=d2 == d0, passed=md <= 1e-4 and d2 == d0)
F7 = dict(zero_adapter_bit_identical=zero_same, trained_adapter_max_change=float((PU - P0).abs().max()), trained_adapter_mean_change=float((PU - P0).abs().mean()))
# 8. replay
if real:
    def read(b):
        t = tempfile.mktemp('.mkv'); Path(t).write_bytes(b); x = subprocess.run(['ffmpeg', '-nostdin', '-v', 'error', '-i', t, '-f', 'rawvideo', '-pix_fmt', 'bgr24', '-'], capture_output=True, check=True).stdout; os.unlink(t); return np.frombuffer(x, np.uint8).reshape(-1, 512, 512, 3)
    def pix(raw_, b):
        with torch.no_grad(): p = vae.vae.decode(raw_ / vae.scaling_factor).sample
        p = ((p / 2 + .5).clamp(0, 1).permute(0, 2, 3, 1).numpy() * 255).round().astype('uint8')[0, ..., ::-1]; w, h = b[2] - b[0], b[3] - b[1]; p = cv2.resize(p, (w, h)); return p[int(.62 * h):int(.88 * h), int(.32 * w):int(.68 * w)].astype(np.float32)
    ARMS = ['frozen', 'lora42', 'lora123', 'lora2026']; rows = []
    for sp in D:
        d = D[sp]; b = d['box']; w, h = b[2] - b[0], b[3] - b[1]; o = f'HDTF_CONFIRM_{int(sp[-3:]) + 1:03d}'
        ar = {m: read(ARCH[sp].read(f'renders/{sp}/query1/{m}.mkv')) for m in ARMS}; assert all(len(x) == 200 for x in ar.values())
        st = {'frozen': None, 'other_speaker': load(o, 42)['state'], **{f'lora{s}': load(sp, s)['state'] for s in (42, 123, 2026)}}; rp = {}
        for m, s in st.items():
            H = install(arm) if s else {}
            if s: load_adapters(H, s)
            for t in (50, 100, 150):
                with torch.no_grad(): rp[m, t] = pix(prediction(d['z'], d['c'][t:t+1]), b)
            if s: remove(H)
        for t in (50, 100, 150):
            for m in ARMS:
                x = ar[m][t][b[1] + int(.62 * h):b[1] + int(.88 * h), b[0] + int(.32 * w):b[0] + int(.68 * w)].astype(np.float32); e = {k: float(np.abs(rp[k, t] - x).mean()) for k in st}
                rows.append(dict(speaker=sp, frame=t, archived=m, difference=e, closest=min(e, key=e.get)))
        print(sp, 'replayed', [r['closest'] == r['archived'] for r in rows[-12:]], [round(r['difference'][r['archived']], 3) for r in rows[-12:]], flush=True)
    own = [r['difference'][r['archived']] for r in rows]; oth = [min(v for k, v in r['difference'].items() if k != r['archived']) for r in rows]
    put('8_replay', reference_frames_match_training_record=all(d['ref_ok'] for d in D.values()), comparisons=len(rows), closest_is_own_arm=sum(r['closest'] == r['archived'] for r in rows), matched_mean=float(np.mean(own)), matched_max=max(own), nearest_other_mean=float(np.mean(oth)), nearest_other_min=min(oth),
        frozen_replay_vs_adapted_archive=float(np.mean([r['difference']['frozen'] for r in rows if r['archived'] != 'frozen'])), other_speaker_vs_own=float(np.mean([r['difference']['other_speaker'] for r in rows if r['archived'] == 'lora42'])), rows=rows, passed=all(r['closest'] == r['archived'] for r in rows) and max(own) <= 1.0)
# 7, second part: the earlier fault, on the same architecture without loading the weights
del base, base_params, unet; torch.manual_seed(1234); unet = UNet2DConditionModel(**cfg).eval().requires_grad_(False); base_params = list(unet.parameters()); versions = [p._version for p in base_params]
with torch.no_grad(): N0 = prediction(Z, C)
H = install(arm); load_adapters(H, trained)
with torch.no_grad(): N1 = prediction(Z, C)
F7.update(random_backbone_adapter_max_change=float((N1 - N0).abs().max()), random_backbone_adapter_mean_change=float((N1 - N0).abs().mean()), l1_to_enrollment_latent_loaded=float(loss_fn(P0, Y)), l1_to_enrollment_latent_random_backbone=float(loss_fn(N0, Y)))
put('7_functional', **F7, passed=zero_same and F7['trained_adapter_max_change'] > 1e-3)
print('ALL PASSED' if all(v['passed'] for v in R.values()) else 'FAILED: ' + str([k for k, v in R.items() if not v['passed']]))
