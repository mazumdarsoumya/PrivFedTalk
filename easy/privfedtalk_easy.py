"""PrivFedTalk, easy version: make a talking video from a photo, or train an add-on on your own video.

  python easy/privfedtalk_easy.py setup
  python easy/privfedtalk_easy.py render --photo me.jpg --audio speech.wav --out talk.mp4 --consent
  python easy/privfedtalk_easy.py train  --video me.mp4 --out my_addon.pt --consent
  python easy/privfedtalk_easy.py render --photo me.jpg --audio speech.wav --addon my_addon.pt --out talk.mp4 --consent

The recipe is that of the paper: LoRA rank 4 on the last ten audio cross-attention output layers of MuseTalk 1.5,
256 AdamW updates, learning rate 1e-4, masked L1 loss on the lower half of the latent. One part differs: the paper
finds the face with DWPose, this script with YuNet and OpenCV LBF landmarks, which are easier to install. Numbers
from this script are therefore not the numbers of the paper. Runs on a GPU if there is one, else on the CPU (slow).
"""
import argparse, hashlib, json, math, os, random, subprocess, sys, tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent
MUSE, W = ROOT / 'MuseTalk', ROOT / 'weights'
COMMIT = 'c7513c27150a86d8c11222a5058940269fd06196'
UNET_SHA = '7ebf6c98c181e20838e4c0054e96e944ac60d5d692cc01db42839fe11b787007'
HF = 'https://huggingface.co/'
FILES = {
    'musetalkV15/unet.pth': HF + 'TMElyralab/MuseTalk/resolve/main/musetalkV15/unet.pth',
    'musetalkV15/musetalk.json': HF + 'TMElyralab/MuseTalk/resolve/main/musetalkV15/musetalk.json',
    'sd-vae/config.json': HF + 'stabilityai/sd-vae-ft-mse/resolve/main/config.json',
    'sd-vae/diffusion_pytorch_model.safetensors': HF + 'stabilityai/sd-vae-ft-mse/resolve/main/diffusion_pytorch_model.safetensors',
    'whisper/config.json': HF + 'openai/whisper-tiny/resolve/main/config.json',
    'whisper/model.safetensors': HF + 'openai/whisper-tiny/resolve/main/model.safetensors',
    'whisper/preprocessor_config.json': HF + 'openai/whisper-tiny/resolve/main/preprocessor_config.json',
    'parse/79999_iter.pth': HF + 'ManyOtherFunctions/face-parse-bisent/resolve/main/79999_iter.pth',
    'yunet.onnx': HF + 'opencv/face_detection_yunet/resolve/main/face_detection_yunet_2023mar.onnx',
    'lbfmodel.yaml': 'https://raw.githubusercontent.com/kurnianggoro/GSOC2017/master/data/lbfmodel.yaml',
}
SEED, FPS, RANK, LAYERS = 42, 25, 4, 10


def setup():
    if not MUSE.exists():
        subprocess.run(['git', 'clone', 'https://github.com/TMElyralab/MuseTalk.git', str(MUSE)], check=True)
    subprocess.run(['git', '-C', str(MUSE), 'checkout', '-q', COMMIT], check=True)
    for name, url in FILES.items():
        p = W / name; p.parent.mkdir(parents=True, exist_ok=True)
        if not p.exists():
            print('downloading', name, flush=True)
            part = p.with_name(p.name + '.part')
            subprocess.run(['curl', '-fL', '--retry', '3', '-o', str(part), url], check=True); part.rename(p)
    h = hashlib.sha256()
    with open(W / 'musetalkV15/unet.pth', 'rb') as f:
        for b in iter(lambda: f.read(1 << 22), b''): h.update(b)
    if h.hexdigest() != UNET_SHA: sys.exit('The MuseTalk weights are not the version used in the paper.')
    print('Setup is complete. The weights are the version used in the paper.')


class Talker:
    def __init__(self):
        if not (W / 'musetalkV15/unet.pth').exists(): sys.exit('Run the setup command first.')
        global np, cv2, torch, F, get_image
        import numpy as np, cv2, torch
        from torch.nn import functional as F
        from diffusers import AutoencoderKL, UNet2DConditionModel
        from transformers import WhisperModel
        sys.path.insert(0, str(MUSE))
        from musetalk.utils.audio_processor import AudioProcessor
        from musetalk.models.unet import PositionalEncoding
        from musetalk.utils.blending import get_image
        from musetalk.utils import face_parsing as fpm
        self.dev = d = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        print('running on', d, flush=True)
        self.unet = UNet2DConditionModel(**json.loads((W / 'musetalkV15/musetalk.json').read_text()))
        self.unet.load_state_dict(torch.load(W / 'musetalkV15/unet.pth', map_location='cpu', mmap=True, weights_only=True), assign=True)
        self.unet = self.unet.float().to(d).eval().requires_grad_(False)
        self.vae = AutoencoderKL.from_pretrained(str(W / 'sd-vae')).to(d).eval().requires_grad_(False)
        self.whisper = WhisperModel.from_pretrained(str(W / 'whisper')).to(d).eval().requires_grad_(False)
        self.audio = AudioProcessor(feature_extractor_path=str(W / 'whisper')); self.pe = PositionalEncoding(d_model=384).to(d)
        from musetalk.utils.face_parsing import resnet
        resnet.Resnet18.init_weight = lambda s, path: None  # the next file replaces every weight, so the ImageNet file is not needed
        def parser(s):
            net = fpm.BiSeNet(None); net.load_state_dict(torch.load(W / 'parse/79999_iter.pth', map_location='cpu', weights_only=True)); return net.to(d).eval()
        fpm.FaceParsing.model_init = parser
        self.fp = fpm.FaceParsing(left_cheek_width=90, right_cheek_width=90)
        self.yn = cv2.FaceDetectorYN.create(str(W / 'yunet.onnx'), '', (512, 512), .6, .3, 5000)
        self.lbf = cv2.face.createFacemarkLBF(); self.lbf.loadModel(str(W / 'lbfmodel.yaml'))

    # face geometry
    def points(self, im):
        """68 landmarks of the largest face, or None."""
        self.yn.setInputSize((im.shape[1], im.shape[0])); r = self.yn.detect(im)[1]
        if r is None: return None
        x, y, w, h = max(r, key=lambda a: a[2] * a[3])[:4]; s = max(w, h); cx, cy = x + w / 2, y + h / 2 + .05 * h
        box = np.array([[cx - s / 2, cy - s / 2, s, s]]).round().astype(np.int32)
        ok, p = self.lbf.fit(cv2.cvtColor(im, cv2.COLOR_BGR2GRAY), box)
        return np.asarray(p[0]).reshape(68, 2).astype(np.float64) if ok else None

    @staticmethod
    def box(p, im):
        """MuseTalk 1.5 crop: from the landmarks, with the nose bridge in the middle and 10 extra pixels below the chin."""
        half = p[29, 1]; top = max(0, half - (p[:, 1].max() - half))
        return max(0, int(p[:, 0].min())), int(top), min(im.shape[1], int(p[:, 0].max())), min(im.shape[0], int(p[:, 1].max()) + 10)

    def crop(self, im, b): return cv2.resize(im[b[1]:b[3], b[0]:b[2]], (256, 256), interpolation=cv2.INTER_LANCZOS4)

    # latents, audio, network
    def encode(self, im, hide=False):
        x = torch.from_numpy(im[..., ::-1].copy()).permute(2, 0, 1)[None].float().to(self.dev) / 255
        if hide: x[:, :, 128:] = 0
        with torch.no_grad(): return self.vae.encode(x * 2 - 1).latent_dist.mode() * self.vae.config.scaling_factor

    def condition(self, im, b): c = self.crop(im, b); return torch.cat([self.encode(c, True), self.encode(c)], 1)

    def prompts(self, wav):
        with torch.no_grad():
            f, n = self.audio.get_audio_feature(str(wav))
            return self.pe(self.audio.get_whisper_chunk(f, self.dev, torch.float32, self.whisper, n, fps=FPS, audio_padding_length_left=2, audio_padding_length_right=2))

    def predict(self, z, a): return self.unet(z, torch.zeros(1, device=self.dev, dtype=torch.long), encoder_hidden_states=a).sample

    # add-on
    def install(self):
        class LoRA(torch.nn.Module):
            def __init__(s, base, name):
                super().__init__(); s.base = base; g = torch.Generator().manual_seed(SEED + int(hashlib.sha256(name.encode()).hexdigest()[:8], 16)); k = 1 / math.sqrt(base.in_features)
                s.A = torch.nn.Parameter(torch.empty(RANK, base.in_features).uniform_(-k, k, generator=g).to(base.weight.device)); s.B = torch.nn.Parameter(torch.zeros(base.out_features, RANK, device=base.weight.device))
            def forward(s, x): return s.base(x) + F.linear(F.linear(x, s.A), s.B) / RANK
        names = [n for n, m in self.unet.named_modules() if n.endswith('attn2.to_out.0')][-LAYERS:]; self.lora = {}
        for n in names:
            owner = self.unet.get_submodule(n.rsplit('.', 1)[0]); owner[0] = self.lora[n] = LoRA(owner[0], n)
        assert sum(p.numel() for m in self.lora.values() for p in (m.A, m.B)) == 64000

    def load(self, path):
        s = torch.load(path, map_location='cpu', weights_only=True)['state']; self.install(); assert set(s) == set(self.lora), 'This add-on is for another model.'
        with torch.no_grad():
            for n, m in self.lora.items(): m.A.copy_(s[n]['A']); m.B.copy_(s[n]['B'])


def to_wav(src, dst): subprocess.run(['ffmpeg', '-v', 'error', '-y', '-i', str(src), '-vn', '-ac', '1', '-ar', '16000', str(dst)], check=True)


def fit(im, side=720):
    k = min(1, side / max(im.shape[:2])); return cv2.resize(im, (int(im.shape[1] * k) // 2 * 2, int(im.shape[0] * k) // 2 * 2), interpolation=cv2.INTER_AREA)


def render(a):
    t = Talker(); im = cv2.imread(a.photo)
    if im is None: sys.exit('The photo could not be opened.')
    im = fit(im); p = t.points(im)
    if p is None: sys.exit('No face was found. Use a clear front view.')
    b = t.box(p, im); z = t.condition(im, b)
    if a.addon: t.load(a.addon)
    with tempfile.TemporaryDirectory() as tmp:
        wav = Path(tmp) / 'a.wav'; to_wav(a.audio, wav); au = t.prompts(wav); n = len(au); h, w = im.shape[:2]; frames = []
        for i in range(n):
            with torch.no_grad():
                x = t.vae.decode(t.predict(z, au[i:i + 1]) / t.vae.config.scaling_factor).sample
            patch = ((x[0] / 2 + .5).clamp(0, 1).permute(1, 2, 0).float().cpu().numpy() * 255).round().astype('uint8')[..., ::-1]
            g = np.ascontiguousarray(get_image(im.copy(), cv2.resize(patch, (b[2] - b[0], b[3] - b[1])), list(b), mode='jaw', fp=t.fp))
            s = max(.4, w / 1100); cv2.rectangle(g, (0, h - int(34 * s) - 6), (int(300 * s), h), (0, 0, 0), -1); cv2.putText(g, 'AI-generated video', (int(8 * s), h - int(12 * s)), cv2.FONT_HERSHEY_SIMPLEX, .9 * s, (255, 255, 255), max(1, round(1.6 * s)), cv2.LINE_AA)
            frames.append(g)
            if i % 25 == 0: print(f'frame {i} of {n}', flush=True)
        q = subprocess.Popen(['ffmpeg', '-v', 'error', '-y', '-f', 'rawvideo', '-pix_fmt', 'bgr24', '-s', f'{w}x{h}', '-r', str(FPS), '-i', '-', '-i', str(wav), '-c:v', 'libx264', '-pix_fmt', 'yuv420p', '-crf', '18', '-c:a', 'aac', '-shortest', '-metadata', 'comment=AI-generated video made with PrivFedTalk', '-movflags', '+faststart', a.out], stdin=subprocess.PIPE)
        for i in range(n): q.stdin.write(frames[min(n - 1, max(0, i + a.shift))].tobytes())
        q.stdin.close()
        if q.wait(): sys.exit('ffmpeg failed.')
    print('saved', a.out)


def train(a):
    t = Talker(); random.seed(SEED); np.random.seed(SEED); torch.manual_seed(SEED)
    IDX = np.array([27, 28, 29, 36, 39, 42, 45])
    with tempfile.TemporaryDirectory() as tmp:
        v, wav = Path(tmp) / 'v.mp4', Path(tmp) / 'a.wav'; to_wav(a.video, wav)
        subprocess.run(['ffmpeg', '-v', 'error', '-y', '-t', '60', '-i', a.video, '-an', '-r', str(FPS), '-vf', 'scale=720:720:force_original_aspect_ratio=decrease:force_divisible_by=2', '-crf', '12', str(v)], check=True)
        cap = cv2.VideoCapture(str(v)); ok, ref = cap.read(); p0 = t.points(ref) if ok else None
        if p0 is None: sys.exit('No face was found in the first frame.')
        b = t.box(p0, ref); z = t.condition(ref, b); au = t.prompts(wav); pool, keep, j = [], [], 0
        while True:
            j += 1; ok, fr = cap.read()
            if not ok or j >= len(au) - 2: break
            if j < 8 or (j - 8) % 25 > 1: continue
            p = t.points(fr)
            if p is None: keep = []; continue
            M, _ = cv2.estimateAffinePartial2D(p[IDX], p0[IDX], method=cv2.LMEDS)
            if M is None: keep = []; continue
            y = t.encode(t.crop(cv2.warpAffine(fr, M, (ref.shape[1], ref.shape[0]), borderMode=cv2.BORDER_REFLECT_101), b))
            keep = [(j, y)] if (j - 8) % 25 == 0 else keep + [(j, y)]
            if len(keep) == 2: pool.append(keep); keep = []
    if len(pool) < a.min_pairs: sys.exit(f'Only {len(pool)} usable moments were found. Use about 60 seconds with the face in view.')
    print(len(pool), 'moments ready, training', a.steps, 'updates', flush=True); t.install()
    params = [q for q in t.unet.parameters() if q.requires_grad]; opt = torch.optim.AdamW(params, lr=1e-4, weight_decay=0); rng = np.random.default_rng(SEED); order = []
    while len(order) < a.steps: order += [int(i) for i in rng.permutation(len(pool))]
    for i, k in enumerate(order[:a.steps], 1):
        opt.zero_grad(set_to_none=True); total = 0
        for j, y in pool[k]:
            loss = (t.predict(z, au[j:j + 1]) - y)[:, :, 16:].abs().mean() / 2; loss.backward(); total += float(loss.detach())
        torch.nn.utils.clip_grad_norm_(params, 1.0, error_if_nonfinite=True); opt.step()
        if i % 16 == 0 or i == a.steps: print(f'update {i} of {a.steps}, loss {total:.4f}', flush=True)
    torch.save({'state': {n: {'A': m.A.detach().cpu(), 'B': m.B.detach().cpu()} for n, m in t.lora.items()}, 'steps': a.steps, 'seed': SEED}, a.out)
    print('saved', a.out, '. This file is personal data. Do not share it without thinking.')


if __name__ == '__main__':
    P = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter); S = P.add_subparsers(dest='cmd', required=True); S.add_parser('setup')
    r = S.add_parser('render'); r.add_argument('--photo', required=True); r.add_argument('--audio', required=True); r.add_argument('--addon'); r.add_argument('--out', default='talk.mp4'); r.add_argument('--shift', type=int, default=0, help='frames: 1 or 2 if the lips come late, -1 or -2 if they come early')
    q = S.add_parser('train'); q.add_argument('--video', required=True); q.add_argument('--out', default='my_addon.pt'); q.add_argument('--steps', type=int, default=256); q.add_argument('--min-pairs', type=int, default=20)
    for x in (r, q): x.add_argument('--consent', action='store_true', help='confirms that the person shown agreed')
    a = P.parse_args()
    if a.cmd == 'setup': setup()
    else:
        if not a.consent: sys.exit('Add --consent to confirm that the person shown is you or has agreed.')
        (render if a.cmd == 'render' else train)(a)
