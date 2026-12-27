"""Lip-aperture series with the unchanged Lips class of R20-A (Haar, YuNet only where Haar finds no face, LBF landmarks)."""
import sys,json
from pathlib import Path
import cv2,numpy as np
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


def read(p):
    c=cv2.VideoCapture(str(p));f=[]
    while True:
        ok,x=c.read()
        if not ok:break
        f.append(x)
    c.release();assert len(f)==197 and f[0].shape==(512,512,3),(str(p),len(f));return f
if __name__=='__main__':
    work,out,arms=Path(sys.argv[1]),Path(sys.argv[2]),sys.argv[3].split(',');lips=Lips(str(work/'lbfmodel.yaml'),str(work/'yunet.onnx'));S={}
    for d in sorted(x for x in (work/'av_clips').glob('*/*') if x.is_dir()):
        rec={}
        for a in arms:
            v,_=lips.series(read(d/(a+'.mkv')));rec[a]=[None if np.isnan(x) else float(x) for x in v];rec[a+'_yunet']=lips.n_yunet;lips.n_yunet=0
        S[d.parent.name+'|'+d.name]=rec;(out/'aperture_series.json').write_text(json.dumps(S));print('aperture',d.parent.name,d.name,flush=True)
