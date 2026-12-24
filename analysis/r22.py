"""R22: phoneme-viseme test, 2x2 reconstruction with timing, fixed qualitative frames. CPU only."""
import argparse, csv, glob, json, os, sys, tempfile
from pathlib import Path
import cv2, numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent))
import r20_aperture as A
IDX = [27, 28, 29, 36, 39, 42, 45]; ARMS = A.ARMS; QUAL = ('006', '010', '020', '026')
BIL = {'p','b','m','mʲ','pː','pʲ','ph','bʲ','bː','bʰ','pʰ'}
OPEN = {'a','aː','æ','æː','ɑ','ɑː','ɑːɹ','aɪ','aʊ','aɪɚ','aɪə'}


def audio(src, start):
    import subprocess
    a = start * 640; af = f'aresample=16000:async=0,atrim=start_sample={a}:end_sample={a + 128000},asetpts=N/SR/TB'
    raw = subprocess.run(['ffmpeg','-nostdin','-v','error','-copyts','-i',src,'-map','0:a:0','-vn','-af',af,'-ac','1','-ar','16000','-f','s16le','-'], check=True, capture_output=True).stdout
    return np.frombuffer(raw, np.int16).astype(np.float32)[:128000] / 32768


class Phon:
    def __init__(self):
        import torch
        from huggingface_hub import hf_hub_download as h
        from transformers import Wav2Vec2ForCTC
        n = 'facebook/wav2vec2-lv-60-espeak-cv-ft'; self.t = torch
        self.m = Wav2Vec2ForCTC.from_pretrained(n).eval(); self.v = {i: s for s, i in json.load(open(h(n, 'vocab.json'))).items()}
    def __call__(self, x):
        x = (x - x.mean()) / np.sqrt(x.var() + 1e-7)
        with self.t.inference_mode(): L = self.m(self.t.tensor(x)[None]).logits[0].argmax(-1).numpy()
        ev, i, T = [], 0, len(L)
        while i < T:
            j = i
            while j + 1 < T and L[j + 1] == L[i]: j += 1
            s = self.v[int(L[i])]
            if not s.startswith('<'): ev.append([s, float((i + j) / 2 * 320 + 200) / 16000])
            i = j + 1
        return ev


def V(ap, ev, k, closing=True):
    ap = np.asarray(ap, float); n = len(ap); rk = np.array([(np.sum(ap < v) + .5 * np.sum(ap == v)) / n for v in ap])
    f = lambda t: (1 - rk[max(0, t-2):t+3].min()) if closing else rk[max(0, t-2):t+3].max()
    T = [int(25 * t) - k for t in ev]; T = [t for t in T if 2 <= t < n - 2]
    if len(T) < 3: return None
    return float(np.mean([f(t) for t in T]) - np.mean([f(t) for t in range(2, n - 2)]))


def sim(src, dst):
    M, _ = cv2.estimateAffinePartial2D(src.astype(np.float32), dst.astype(np.float32), method=cv2.LMEDS); return M


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--cohort', required=True); ap.add_argument('--media-root', required=True)
    ap.add_argument('--out', required=True); ap.add_argument('--lags', required=True); ap.add_argument('--yunet', required=True); ap.add_argument('--no-phonemes', action='store_true')
    a = ap.parse_args(); out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    K = json.load(open(a.lags)); names = ['real_control'] + ARMS; model = out / 'lbfmodel.yaml'
    if not model.exists():
        import urllib.request; urllib.request.urlretrieve(A.LBF_URL, model)
    lips = A.Lips(str(model), a.yunet); ph = None if a.no_phonemes else Phon()
    co = {r['speaker'][-3:]: r for r in csv.DictReader(open(a.cohort))}; arch = A.find_render_archives(a.media_root); rows = []; tiles = {}
    for key in sorted(K):
        s, q = key.split('|')
        if s not in co: continue
        sp = 'HDTF_CONFIRM_' + s; row = co[s]; src = row['source_path']
        if not os.path.exists(src): src = glob.glob(os.path.join(a.media_root, '**', os.path.basename(src)), recursive=True)[0]
        st = int(row[f'query{q}_start_frame']); other = dict(zip(names, K[s + '|' + ('2' if q == '1' else '1')]))
        z = A.open_archive(arch[sp]); fr = {'real_control': A.real_clip(src, st)}
        for m in ARMS: fr[m] = A.render_frames(z.read(f'renders/{sp}/query{q}/{m}.mkv'))
        S, P = {}, {}
        for m, f in fr.items(): S[m], P[m] = lips.series(f)
        ev = ph(audio(src, st)) if ph else [['p', 1.0 + i * .7] for i in range(8)]
        bil = [t for x, t in ev if x in BIL]; opn = [t for x, t in ev if x in OPEN]
        rec = dict(speaker=s, query=q, n_bilabial=len(bil), n_open=len(opn), n_phonemes=len(ev), arms={})
        # reference pose = generated frame landmarks of the frozen clip (static enrollment frame), upper face only
        ref = np.median([p[IDX] for p in P['frozen'] if p is not None], axis=0); warp = {}
        for t in range(6, 194):
            p = P['real_control'][t]
            if p is None: continue
            M = sim(p[IDX], ref)
            if M is None: continue
            w = cv2.warpAffine(fr['real_control'][t], M, (512, 512), flags=cv2.INTER_LINEAR); pw = p @ M[:, :2].T + M[:, 2]; mm = pw[48:68]
            pad = max(8, int(np.ptp(mm[:, 0]) * .2)); x0, x1 = max(0, int(mm[:, 0].min()) - pad), min(512, int(mm[:, 0].max()) + pad + 1); y0, y1 = max(0, int(mm[:, 1].min()) - pad), min(512, int(mm[:, 1].max()) + pad + 1)
            if x1 - x0 >= 11 and y1 - y0 >= 11: warp[t] = (w[y0:y1, x0:x1].astype(np.float32), (x0, x1, y0, y1), mm)
        eye = float(np.linalg.norm(ref[3] - ref[6]))
        for m in names:
            r = {}
            if not np.isnan(S[m]).any():
                r.update(V0=V(S[m], bil, 0), Vc=V(S[m], bil, other[m]), O0=V(S[m], opn, 0, False), Oc=V(S[m], opn, other[m], False))
            if m != 'real_control':
                L = other['real_control'] - other[m]; r['L'] = L
                for tag, sh in (('u', 0), ('c', L)):
                    ps, nm = [], []
                    for t, (w, b, mm) in warp.items():
                        g = fr[m][t + sh][b[2]:b[3], b[0]:b[1]].astype(np.float32); ps.append(10 * np.log10(65025 / max(1e-6, float(((g - w) ** 2).mean()))))
                        if P[m][t + sh] is not None: nm.append(float(np.linalg.norm(P[m][t + sh][48:68] - mm, axis=1).mean() / eye))
                    r['psnr_' + tag] = float(np.mean(ps)); r['nmle_' + tag] = float(np.mean(nm)); r['n'] = len(ps)
            rec['arms'][m] = r
        rows.append(rec); (out / 'r22_rows.json').write_text(json.dumps(rows))
        if q == '1' and s in QUAL:
            w = np.asarray(S['real_control'][40:64]); pick = [40 + int(np.nanargmin(w)), 40 + int(np.nanargmax(w))]; L = other['real_control'] - other['lora42']; T = []
            for t in pick:
                M = sim(P['real_control'][t][IDX], ref); R = cv2.warpAffine(fr['real_control'][t], M, (512, 512)); c = P['frozen'][t]; cx, cy = ref[:, 0].mean(), ref[:, 1].mean(); h = 1.45 * eye
                bx = (int(max(0, cx - h)), int(max(0, cy - .75 * h)), int(min(512, cx + h)), int(min(512, cy + 1.25 * h)))
                T.append([cv2.resize(i[bx[1]:bx[3], bx[0]:bx[2]], (240, 240), interpolation=cv2.INTER_CUBIC) for i in (R, fr['frozen'][t], fr['lora42'][t], fr['lora42'][t + L])])
            tiles[s] = dict(frames=pick, L=L); cv2.imwrite(str(out / f'qual_{s}.png'), np.vstack([np.hstack(x) for x in T]))
        print('done', key, len(bil), len(opn), len(warp), flush=True)
    (out / 'qual_index.json').write_text(json.dumps(tiles)); print('rows', len(rows))


if __name__ == '__main__': main()
