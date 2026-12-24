
from pathlib import Path
import json, hashlib, shutil, subprocess
from huggingface_hub import hf_hub_download, HfApi
ROOT=Path.cwd(); models=ROOT/'models'; api=HfApi()
revs={'TMElyralab/MuseTalk':'c9ac4cdcedcae22c186fbbf67261961e246c4760','stabilityai/sd-vae-ft-mse':'31f26fdeee1355a5c34592e401dd41e45d25a493','openai/whisper-tiny':'169d4a4341b33bc18d8881c4b69c2e104e1cc0af','yzd-v/DWPose':'1a7144101628d69ee7a3768d1ee3a094070dc388'}
items=[('TMElyralab/MuseTalk','musetalkV15/musetalk.json','musetalkV15/musetalk.json'),('TMElyralab/MuseTalk','musetalkV15/unet.pth','musetalkV15/unet.pth'),('stabilityai/sd-vae-ft-mse','config.json','sd-vae/config.json'),('stabilityai/sd-vae-ft-mse','diffusion_pytorch_model.bin','sd-vae/diffusion_pytorch_model.bin'),('openai/whisper-tiny','config.json','whisper/config.json'),('openai/whisper-tiny','pytorch_model.bin','whisper/pytorch_model.bin'),('openai/whisper-tiny','preprocessor_config.json','whisper/preprocessor_config.json'),('yzd-v/DWPose','dw-ll_ucoco_384.pth','dwpose/dw-ll_ucoco_384.pth')]
for repo,name,dest in items:
    p=models/dest; p.parent.mkdir(parents=True,exist_ok=True)
    got=Path(hf_hub_download(repo,name,revision=revs[repo])); p.symlink_to(got.resolve())
(models/'face-parse-bisent').mkdir(exist_ok=True)
# gdown >=6 accepts the file ID positionally. Use this venv's entry point.
from sys import executable
from importlib.metadata import version
parser_weight=models/'face-parse-bisent/79999_iter.pth'
print('gdown version:',version('gdown'),flush=True)
assert version('gdown')=='6.5.2'
subprocess.run([str(Path(executable).parent/'gdown'),'154JgKpzCPW82qINcVieuPH3fZ2e0P812','-O',str(parser_weight)],check=True)
assert parser_weight.is_file() and parser_weight.stat().st_size>1_000_000, 'Face parser weight missing or truncated'
with parser_weight.open('rb') as f:
    assert not f.read(256).lstrip().lower().startswith((b'<!doctype html',b'<html')), 'Face parser download returned HTML'
print('Face parser weight downloaded:',parser_weight.stat().st_size,'bytes',flush=True)
subprocess.run(['curl','-fL','https://download.pytorch.org/models/resnet18-5c106cde.pth','-o',str(models/'face-parse-bisent/resnet18-5c106cde.pth')],check=True)
def sha(p):
    h=hashlib.sha256()
    with open(p,'rb') as f:
        for b in iter(lambda:f.read(1<<20),b''): h.update(b)
    return h.hexdigest()
assert sha(models/'musetalkV15/unet.pth')=='7ebf6c98c181e20838e4c0054e96e944ac60d5d692cc01db42839fe11b787007'
actual={str(p.relative_to(models)):sha(p) for p in models.rglob('*') if p.is_file()}
expected={'whisper/pytorch_model.bin': '9607f98a2b22d9e229ae43c52ecea79dcede9e0c5cfae67e8da6eda86d8aac1d', 'whisper/config.json': 'ffdccec4f3211f4c63310f2b7098f309fe70f3952cedc5e4d11e43f5b2379b98', 'whisper/preprocessor_config.json': '9b5cd03a36fbb8a627c64d98a5b5b126ead95a77720723944487311f0110b666', 'musetalkV15/unet.pth': '7ebf6c98c181e20838e4c0054e96e944ac60d5d692cc01db42839fe11b787007', 'musetalkV15/musetalk.json': '5b6923aee04d71692e0e9846c471e0a4ea07a4f686d39545e472bd4ba17e1b47', 'dwpose/dw-ll_ucoco_384.pth': '0d9408b13cd863c4e95a149dd31232f88f2a12aa6cf8964ed74d7d97748c7a07', 'sd-vae/config.json': '92d3dfb746fca211a2c9e019e285f8597412211728dce3c5bcf4eda0f2d62e7e', 'sd-vae/diffusion_pytorch_model.bin': '1b4889b6b1d4ce7ae320a02dedaeff1780ad77d415ea0d744b476155c6377ddc', 'face-parse-bisent/79999_iter.pth': '468e13ca13a9b43cc0881a9f99083a430e9c0a38abd935431d1c28ee94b26567', 'face-parse-bisent/resnet18-5c106cde.pth': '5c106cde386e87d4033832f2996f5493238eda96ccf559d1d62760c4de0613f8'}
assert actual==expected, 'Model weight hash mismatch'
print(json.dumps({'revisions':revs,'hashes':actual},indent=2))
