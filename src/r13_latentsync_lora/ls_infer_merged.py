"""LatentSync's own scripts/inference.py, unchanged, with a saved adapter merged into the U-Net weights right after loading.
--check_zero: load the U-Net, merge a zero adapter, require bit-identical weights everywhere, exit (no render)."""
import sys, os, runpy, json, hashlib, torch
pkg=os.environ["R13_PKG"];sys.path.insert(0,pkg);sys.path.insert(0,os.getcwd())
import ls_lora
from latentsync.models import unet as U
adapter=os.environ["R13_ADAPTER"];report=os.environ.get("R13_MERGE_REPORT","")
orig=U.UNet3DConditionModel.from_pretrained.__func__
def digest(m):
    h=hashlib.sha256()
    for n,p in sorted(m.state_dict().items()):h.update(n.encode());h.update(p.detach().cpu().contiguous().view(torch.uint8).numpy().tobytes() if p.dtype!=torch.bool else p.cpu().numpy().tobytes())
    return h.hexdigest()
if adapter=="check_zero":
    from omegaconf import OmegaConf
    cfg=OmegaConf.load(sys.argv[1]);m,_=orig(U.UNet3DConditionModel,OmegaConf.to_container(cfg.model),"checkpoints/latentsync_unet.pt",device="cpu")
    d0=digest(m);r=ls_lora.merge_into(m,ls_lora.zero_state(0),0);d1=digest(m)
    res=dict(base_digest=d0,zero_merged_digest=d1,identical=d0==d1,changed=sum(x["changed"] for x in r.values()))
    json.dump(res,open(report,"w"),indent=2);print(res,flush=True);assert res["identical"] and res["changed"]==0;sys.exit(0)
def patched(cls,*a,**k):
    m,x=orig(cls,*a,**k);st=torch.load(adapter,map_location="cpu");r=ls_lora.merge_into(m,st,0)
    if report:json.dump(dict(adapter_sha256=hashlib.sha256(open(adapter,"rb").read()).hexdigest(),merge=r),open(report,"w"),indent=2)
    print("adapter merged:",adapter,sum(v["changed"] for v in r.values()),"weights changed",flush=True);return m,x
U.UNet3DConditionModel.from_pretrained=classmethod(patched)
sys.argv=["scripts/inference.py"]+sys.argv[1:]
runpy.run_module("scripts.inference",run_name="__main__",alter_sys=True)
