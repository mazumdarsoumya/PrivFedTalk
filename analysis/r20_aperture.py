"""R20: independent (non-SyncNet) check of audio-visual timing, plus a qualitative frame pack.

For every R15 held-out speaker and query (query1, query2) the script
  1. cuts the real query clip from the HDTF source exactly as the R15 scorer did
     (25 fps, frames [start, start+200), letterbox to 512x512) and its 16 kHz audio,
  2. decodes the generated renders (frozen, lora42, lora123, lora2026),
  3. measures the inner-lip aperture of every frame with OpenCV LBF 68-point landmarks
     (mean of the three inner-lip gaps 61-67, 62-66, 63-65, divided by the outer-eye distance 36-45),
  4. writes per-frame aperture series and the audio RMS envelope (40 ms hops) to r20_series.json.
The statistics are computed afterwards by r20_stats.py from r20_series.json, so the
heavy part (decoding and landmarks) is separated from the analysis.

A qualitative pack (PNG crops, full frames and absolute-difference maps for three speakers
chosen by a fixed rule) is written to qual/.

Usage (Kaggle CPU session with the HDTF dataset, the R15 private media and the R15 cohort file attached):
    python r20_aperture.py --cohort private_cohort.csv --media-root /kaggle/input --out /kaggle/working/R20
"""
from __future__ import annotations

import argparse
import glob
import io
import json
import os
import subprocess
import urllib.request
import wave
import zipfile
from pathlib import Path

import cv2
import numpy as np

N = 200
ARMS = ['frozen', 'lora42', 'lora123', 'lora2026']
QUAL = {'HDTF_CONFIRM_006', 'HDTF_CONFIRM_010', 'HDTF_CONFIRM_020', 'HDTF_CONFIRM_026'}  # fixed in R20 protocol
LBF_URL = 'https://raw.githubusercontent.com/kurnianggoro/GSOC2017/master/data/lbfmodel.yaml'


def read_frames(cmd: list[str]) -> np.ndarray:
    raw = subprocess.run(cmd, check=True, capture_output=True).stdout
    return np.frombuffer(raw, np.uint8).reshape(-1, 512, 512, 3)


def real_clip(src: str, start_frame: int) -> np.ndarray:
    vf = (f'fps=25:start_time=0,trim=start_frame={start_frame}:end_frame={start_frame + N},setpts=PTS-STARTPTS,'
          'scale=512:512:force_original_aspect_ratio=decrease:flags=lanczos,pad=512:512:(ow-iw)/2:(oh-ih)/2:black,setsar=1')
    return read_frames(['ffmpeg', '-nostdin', '-v', 'error', '-copyts', '-i', src, '-map', '0:v:0', '-an', '-vf', vf,
                        '-frames:v', str(N), '-f', 'rawvideo', '-pix_fmt', 'bgr24', '-'])


def real_audio_env(src: str, start_frame: int) -> np.ndarray:
    a = start_frame * 640  # 16000 / 25 samples per frame
    af = f'aresample=16000:async=0,atrim=start_sample={a}:end_sample={a + N * 640},asetpts=N/SR/TB'
    raw = subprocess.run(['ffmpeg', '-nostdin', '-v', 'error', '-copyts', '-i', src, '-map', '0:a:0', '-vn', '-af', af,
                          '-ac', '1', '-ar', '16000', '-f', 's16le', '-'], check=True, capture_output=True).stdout
    x = np.frombuffer(raw, np.int16).astype(np.float64)[: N * 640]
    x = np.pad(x, (0, N * 640 - len(x)))
    return np.sqrt((x.reshape(N, 640) ** 2).mean(1))


def render_frames(data: bytes) -> np.ndarray:
    tmp = Path('/tmp/r20_render.mkv'); tmp.write_bytes(data)
    return read_frames(['ffmpeg', '-nostdin', '-v', 'error', '-i', str(tmp), '-f', 'rawvideo', '-pix_fmt', 'bgr24', '-'])


class Lips:
    def __init__(self, model: str, yunet: str | None = None):
        self.det = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')
        self.fm = cv2.face.createFacemarkLBF(); self.fm.loadModel(model)
        # Amendment R20-A: YuNet is consulted only on frames where the Haar cascade finds no face.
        self.yn = cv2.FaceDetectorYN.create(yunet, '', (512, 512), 0.6, 0.3, 5000) if yunet else None
        self.n_yunet = 0

    def yunet_box(self, f):
        if self.yn is None:
            return None
        self.yn.setInputSize((f.shape[1], f.shape[0])); r = self.yn.detect(f)[1]
        if r is None or not len(r):
            return None
        x, y, w, h = r[np.argmax(r[:, 2] * r[:, 3]), :4]; cx, cy = x + w / 2, y + h / 2; s = w  # square of side w at the box centre
        return np.array([cx - s / 2, cy - s / 2, s, s]).round().astype(int)

    def series(self, frames: np.ndarray):
        ap, pts, box = [], [], None
        for f in frames:
            g = cv2.cvtColor(f, cv2.COLOR_BGR2GRAY)
            d = self.det.detectMultiScale(g, 1.1, 5, minSize=(120, 120))
            if len(d):
                box = d[np.argmax(d[:, 2] * d[:, 3])]
            else:
                yb = self.yunet_box(f)
                if yb is not None:
                    box = yb; self.n_yunet += 1
            if box is None:
                ap.append(np.nan); pts.append(None); continue
            ok, lm = self.fm.fit(g, np.array([box]))
            p = np.asarray(lm[0]).reshape(-1, 2)
            eye = np.linalg.norm(p[36] - p[45])
            ap.append(float(np.mean([np.linalg.norm(p[a] - p[b]) for a, b in ((61, 67), (62, 66), (63, 65))]) / eye))
            pts.append(p)
        return np.array(ap), pts


class DirArchive:
    """Extracted transport: a folder that contains renders/<speaker>/<query>/<arm>.mkv."""
    def __init__(self, root): self.root = Path(root)
    def read(self, name): return (self.root / name).read_bytes()


def open_archive(p):
    return DirArchive(p) if os.path.isdir(p) else zipfile.ZipFile(p)


def find_render_archives(root: str):
    """Return {speaker: archive path or extracted folder} for the R15 private media (.zip, .bin or extracted)."""
    out = {}
    for f in glob.glob(os.path.join(root, '**', 'renders', 'HDTF_CONFIRM_*', 'query1', 'frozen.mkv'), recursive=True):
        out.setdefault(Path(f).parts[-3], str(Path(f).parents[3]))
    for p in glob.glob(os.path.join(root, '**', '*PRIVATE_MEDIA*'), recursive=True):
        if not os.path.isfile(p):
            continue
        try:
            z = zipfile.ZipFile(p)
        except zipfile.BadZipFile:
            continue
        for n in z.namelist():
            if n.startswith('renders/') and n.endswith('/query1/frozen.mkv'):
                out.setdefault(n.split('/')[1], p)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--cohort', required=True)
    ap.add_argument('--media-root', default='/kaggle/input')
    ap.add_argument('--out', required=True)
    ap.add_argument('--speakers', nargs='*')
    ap.add_argument('--yunet', default=None, help='Amendment R20-A: YuNet ONNX used only when Haar finds no face')
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True); (out / 'qual').mkdir(exist_ok=True)
    model = out / 'lbfmodel.yaml'
    if not model.exists():
        urllib.request.urlretrieve(LBF_URL, model)
    lips = Lips(str(model), a.yunet)
    import csv
    cohort = {r['speaker']: r for r in csv.DictReader(open(a.cohort))}
    arch = find_render_archives(a.media_root)
    speakers = a.speakers or sorted(cohort)
    series_path = out / 'r20_series.json'
    series = json.loads(series_path.read_text()) if series_path.exists() else {}
    for sp in speakers:
        if sp not in arch:
            print('no renders for', sp); continue
        z = open_archive(arch[sp]); row = cohort[sp]
        src = row['source_path']
        if not os.path.exists(src):
            hits = glob.glob(os.path.join(a.media_root, '**', os.path.basename(src)), recursive=True)
            src = hits[0]
        for q in ('query1', 'query2'):
            key = f'{sp}|{q}'
            if key in series:
                continue
            start = int(row[f'{q}_start_frame'])
            rec = {'audio_rms': real_audio_env(src, start).tolist()}
            frames = {'real': real_clip(src, start)}
            for arm in ARMS:
                frames[arm] = render_frames(z.read(f'renders/{sp}/{q}/{arm}.mkv'))
            pts_all = {}
            for name, fr in frames.items():
                s, pts = lips.series(fr)
                rec[name] = [None if np.isnan(v) else v for v in s]
                rec[name + '_frames'] = int(len(fr))
                pts_all[name] = pts
            rec['yunet_frames'] = lips.n_yunet; lips.n_yunet = 0
            series[key] = rec
            series_path.write_text(json.dumps(series))
            if q == 'query1' and sp in QUAL:
                np.savez_compressed(out / 'qual' / f'{sp}_{q}_frames40-63.npz',
                                    **{k: frames[k][40:64] for k in ('real', 'frozen', 'lora42')},
                                    **{k + '_landmarks': np.array([p if p is not None else np.full((68, 2), np.nan) for p in pts_all[k][40:64]]) for k in ('real', 'frozen', 'lora42')})
            print('done', key, {k: rec[k + '_frames'] for k in frames})
    print('series for', len(series), 'queries')


if __name__ == '__main__':
    main()
