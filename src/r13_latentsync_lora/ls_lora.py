"""R7.13 adapter transplanted to LatentSync 1.5: rank 4, scale 1/r, A ~ U(+-1/sqrt(fan_in)) from a per-layer seed
(seed + int(sha256(name)[:8],16)), B = 0, FP32 low-rank path. Identical module names and shapes to R7.13."""
import hashlib, math, torch, torch.nn as nn, torch.nn.functional as F
MODULES=[("up_blocks.1.attentions.0.transformer_blocks.0.attn2.to_out.0",1280,1280),("up_blocks.1.attentions.1.transformer_blocks.0.attn2.to_out.0",1280,1280),
 ("up_blocks.1.attentions.2.transformer_blocks.0.attn2.to_out.0",1280,1280),("up_blocks.2.attentions.0.transformer_blocks.0.attn2.to_out.0",640,640),
 ("up_blocks.2.attentions.1.transformer_blocks.0.attn2.to_out.0",640,640),("up_blocks.2.attentions.2.transformer_blocks.0.attn2.to_out.0",640,640),
 ("up_blocks.3.attentions.0.transformer_blocks.0.attn2.to_out.0",320,320),("up_blocks.3.attentions.1.transformer_blocks.0.attn2.to_out.0",320,320),
 ("up_blocks.3.attentions.2.transformer_blocks.0.attn2.to_out.0",320,320),("mid_block.attentions.0.transformer_blocks.0.attn2.to_out.0",1280,1280)]
RANK=4
class Adapter(nn.Module):
    def __init__(self,base,seed,name,rank=RANK):
        super().__init__();self.base=base;self.rank=rank;self.scale=1/rank
        g=torch.Generator(device="cpu").manual_seed(seed+int(hashlib.sha256(name.encode()).hexdigest()[:8],16))
        bound=1.0/math.sqrt(base.in_features);a=torch.empty(rank,base.in_features,dtype=torch.float32);a.uniform_(-bound,bound,generator=g)
        dev=base.weight.device;self.A=nn.Parameter(a.to(dev));self.B=nn.Parameter(torch.zeros(base.out_features,rank,device=dev,dtype=torch.float32))
    def forward(self,x):
        delta=F.linear(F.linear(x.float(),self.A),self.B)*self.scale
        return self.base(x)+delta.to(x.dtype)
def install(unet,seed):
    unet.requires_grad_(False);handles={}
    for name,i,o in MODULES:
        path,leaf=name.rsplit(".",1);owner=unet.get_submodule(path);base=getattr(owner,leaf) if not leaf.isdigit() else owner[int(leaf)]
        assert isinstance(base,nn.Linear) and (base.in_features,base.out_features)==(i,o),name
        ad=Adapter(base,seed,name)
        if leaf.isdigit(): owner[int(leaf)]=ad
        else: setattr(owner,leaf,ad)
        handles[name]=ad
    names=sorted(n for n,p in unet.named_parameters() if p.requires_grad)
    assert len(names)==20 and all(n.endswith((".A",".B")) for n in names),names
    assert sum(p.numel() for p in unet.parameters() if p.requires_grad)==64000
    return handles
def state(handles): return {n:{"A":a.A.detach().cpu().clone(),"B":a.B.detach().cpu().clone()} for n,a in handles.items()}
def load(handles,st):
    with torch.no_grad():
        for n,a in handles.items(): a.A.copy_(st[n]["A"]);a.B.copy_(st[n]["B"])
def merge_into(unet,st,seed):
    """Deployment form: W <- where(delta==0, W, W + scale*B@A) in FP32 on the ten projections; the U-Net keeps its plain
    Linear modules, so inference runs the unchanged base graph. A zero adapter leaves every weight bit identical."""
    out={}
    with torch.no_grad():
        for name,i,o in MODULES:
            path,leaf=name.rsplit(".",1);lin=unet.get_submodule(path)[int(leaf)];assert isinstance(lin,nn.Linear)
            A=st[name]["A"].float();B=st[name]["B"].float();delta=(B@A)*(1/RANK)
            W=lin.weight.data;assert W.dtype==torch.float32 and delta.shape==W.shape
            before=W.clone();W.copy_(torch.where(delta.to(W.device)==0,W,W+delta.to(W.device)))
            out[name]=dict(changed=int((W.view(torch.int32)!=before.view(torch.int32)).sum()),delta_max=float(delta.abs().max()))
    return out
def zero_state(seed):
    return {n:{"A":torch.zeros(RANK,i),"B":torch.zeros(o,RANK)} for n,i,o in MODULES}
