import os,sys,json,time,math,hashlib,subprocess,random
from pathlib import Path
import numpy as np,cv2,torch
from torch import nn
from torch.nn import functional as F
from transformers import WhisperModel
from musetalk.utils.utils import load_all_model
from musetalk.utils.audio_processor import AudioProcessor
from musetalk.utils.preprocessing import get_landmark_and_bbox,coord_placeholder,model as pose_model
from mmpose.apis import inference_topdown
from mmpose.structures import merge_data_samples
from musetalk.utils.face_parsing import FaceParsing
from musetalk.utils.blending import get_image
PREFLIGHT_ONLY=(len(sys.argv)>3 and sys.argv[3]=='preflight'); OUT=Path(sys.argv[1]); deadline=time.monotonic()+int(sys.argv[2]); protocol=json.loads((OUT/'protocol.json').read_text()); rows=json.loads((OUT/'media_manifest.json').read_text())
for r in rows:
    r['home']=str(OUT/'audio'/r['prefix']);r['reference']=str(OUT/r['reference_rel'])
DEV=torch.device('cuda:0');DT=torch.float32; SEED=protocol['seed']; STEPS=protocol['steps'];ARMS=protocol['arms']
assert torch.cuda.is_available();torch.set_num_threads(4);cv2.setNumThreads(1)
assert os.environ.get("CUBLAS_WORKSPACE_CONFIG")==":4096:8"
torch.use_deterministic_algorithms(True, warn_only=False)
torch.backends.cudnn.benchmark=False;torch.backends.cudnn.deterministic=True
torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
def check(): assert time.monotonic()<deadline,'Training budget exhausted; retain partial artifacts'
def save(name,obj):
    p=OUT/name;tmp=p.with_suffix(p.suffix+'.tmp');tmp.write_text(json.dumps(obj,indent=2,default=str));os.replace(tmp,p)
def seed(s=SEED): random.seed(s);np.random.seed(s);torch.manual_seed(s);torch.cuda.manual_seed_all(s)
seed();vae,wrapper,pe=load_all_model(unet_model_path='models/musetalkV15/unet.pth',unet_config='models/musetalkV15/musetalk.json',vae_type='sd-vae',device=DEV)
unet=wrapper.model.to(DEV,DT).eval().requires_grad_(False);vae.vae=vae.vae.to(DEV,DT).eval().requires_grad_(False);pe=pe.to(DEV,DT).eval().requires_grad_(False)
whisper=WhisperModel.from_pretrained('models/whisper').to(DEV,DT).eval().requires_grad_(False);processor=AudioProcessor(feature_extractor_path='models/whisper');fp=FaceParsing(left_cheek_width=90,right_cheek_width=90)
base_params=list(unet.parameters());versions=[p._version for p in base_params]; assert all(not p.requires_grad for p in base_params)
# Only square cross-attention output projections. Counts are computed from actual model shapes.
names=[n for n,m in unet.named_modules() if n.endswith('attn2.to_out.0') and isinstance(m,nn.Linear) and m.in_features==m.out_features]
assert len(names)>=10,'Unexpected U-Net adapter inventory'
# Last layer reproduces R5 smoke; medium uses last ten square projections, not all attention layers.
plan=[]
for arm in ARMS:
    selected=names[-arm['layers']:] if arm['layers'] else [];rank=arm['rank']; shapes=[(n,unet.get_submodule(n).in_features,unet.get_submodule(n).out_features) for n in selected];count=sum(rank*(o+(i if arm['kind']=='lora' else 0)) for n,i,o in shapes)
    plan.append(dict(**arm,modules=shapes,trainable_parameters=count,raw_fp32_payload_bytes=4*count))
assert plan[1]['modules']==plan[2]['modules'] and plan[1]['trainable_parameters']==plan[2]['trainable_parameters']==64000
save('adapter_plan.json',plan)
print('Adapter plan:',[(a['name'],a['trainable_parameters']) for a in plan],flush=True)
save('training_environment.json',dict(torch=torch.__version__,cuda=torch.version.cuda,cudnn=torch.backends.cudnn.version(),device=torch.cuda.get_device_name(0),available_devices=torch.cuda.device_count(),active_device=0,previous_accelerator='NVIDIA L40S',precision='FP32 backbone, VAE, Whisper, adapters and loss; math SDPA for U-Net; no loss scaling'))

class Adapter(nn.Module):
    def __init__(self,base,rank,kind,name):
        super().__init__();self.base=base;self.rank=rank;self.scale=1/rank
        # Per-layer fixed seed, identical initial A for equal-rank comparisons and across speakers.
        g=torch.Generator(device='cpu').manual_seed(SEED+int(hashlib.sha256(name.encode()).hexdigest()[:8],16))
        # PyTorch 2.0.1 has no generator keyword on nn.init.kaiming_uniform_.
        # Its default fan_in, leaky_relu and a=sqrt(5) imply U(-1/sqrt(fan_in), +1/sqrt(fan_in)).
        bound=1.0/math.sqrt(base.in_features)
        a=torch.empty(rank,base.in_features,dtype=torch.float32,device='cpu')
        a.uniform_(-bound,bound,generator=g)
        self.A=nn.Parameter(a.to(base.weight.device),requires_grad=(kind=='lora'));self.B=nn.Parameter(torch.zeros(base.out_features,rank,device=base.weight.device,dtype=torch.float32));
    def forward(self,x):
        # Disable autocast for the low-rank matrices; cast only the residual back to activation dtype.
        delta=F.linear(F.linear(x.float(),self.A),self.B)*self.scale
        return self.base(x)+delta.to(x.dtype)
def install(arm):
    handles={}
    for name,i,o in arm['modules']:
        path,leaf=name.rsplit('.',1);owner=unet.get_submodule(path);base=getattr(owner,leaf);ad=Adapter(base,arm['rank'],arm['kind'],name);ad.eval();setattr(owner,leaf,ad);handles[name]=(owner,leaf,base,ad)
    return handles
def remove(handles):
    for owner,leaf,base,ad in handles.values():setattr(owner,leaf,base)
    assert all(p._version==v and not p.requires_grad for p,v in zip(base_params,versions)),'Frozen base mutated'
def capture(handles): return {n:{'A':a.A.detach().cpu().clone(),'B':a.B.detach().cpu().clone()} for n,(_,_,_,a) in handles.items()}
def load_adapters(handles,state):
    with torch.no_grad():
        for n,(_,_,_,a) in handles.items():a.A.copy_(state[n]['A']);a.B.copy_(state[n]['B'])
def decode(p):
    cap=cv2.VideoCapture(str(p));frames=[]
    while True:
        ok,x=cap.read()
        if not ok:break
        frames.append(x)
    cap.release();return frames
@torch.no_grad()
def landmarks(img):
    result=merge_data_samples(inference_topdown(pose_model,img)).pred_instances
    pts=np.asarray(result.keypoints)[0,23:91].astype(np.float32);scores=np.asarray(result.keypoint_scores)[0,23:91];assert pts.shape==(68,2)
    idx=np.array([27,28,29,36,39,42,45]);assert np.isfinite(pts[idx]).all() and np.min(scores[idx])>=.3,'Unreliable upper-face landmarks'
    return pts[idx]
def similarity(src,dst):
    # Least squares orientation-preserving similarity; no mouth landmarks enter transform.
    x=src-src.mean(0);y=dst-dst.mean(0);u,s,vt=np.linalg.svd(x.T@y);R=vt.T@u.T
    if np.linalg.det(R)<0:vt[-1]*=-1;R=vt.T@u.T
    scale=float((y*(x@R.T)).sum()/(x*x).sum());assert .70<=scale<=1.40,'Alignment scale outside preregistered range'
    A=scale*R;t=dst.mean(0)-A@src.mean(0);pred=src@A.T+t
    eye=max(1.,float(np.linalg.norm(dst[-1]-dst[-4])));err=float(np.sqrt(np.mean(np.sum((pred-dst)**2,axis=1)))/eye);assert err<=.12,'Upper-face alignment residual too large'
    return np.column_stack((A,t)),err
@torch.no_grad()
def prompts(wav):
    f,n=processor.get_audio_feature(str(wav));chunks=processor.get_whisper_chunk(f,DEV,DT,whisper,n,fps=25,audio_padding_length_left=2,audio_padding_length_right=2);return pe(chunks).detach().cpu()
@torch.no_grad()
def target_latent(im):
    x=vae.preprocess_img(im,half_mask=False).to(DEV,DT);return (vae.vae.encode(x).latent_dist.mode()*vae.scaling_factor).detach().cpu()
def crop(im,box):
    x1,y1,x2,y2=box;return cv2.resize(im[y1:y2,x1:x2],(256,256),interpolation=cv2.INTER_LANCZOS4)
numerical=[]
def finite(label,x):
    x=x.detach();valid=torch.isfinite(x);ok=bool(valid.all());v=x[valid].float();record=dict(label=label,shape=list(x.shape),dtype=str(x.dtype),finite=ok,nonfinite=int((~valid).sum()),max_abs=float(v.abs().max()) if v.numel() else None)
    numerical.append(record);save('numerical_audit.json',numerical)
    assert ok, f'Nonfinite tensor: {label}; inspect numerical_audit.json'
    return x

# R7 modifications begin here. Original R6 routines above are unchanged.
from skimage.metrics import structural_similarity
import csv
def prediction(z,a):
    # PyTorch 2.0 math attention path for reproducible comparisons and FP32 gradients.
    with torch.backends.cuda.sdp_kernel(enable_flash=False,enable_math=True,enable_mem_efficient=False):
        return unet(z.to(DEV,DT),torch.zeros(1,device=DEV,dtype=torch.long),encoder_hidden_states=a.to(DEV,DT)).sample

def loss_fn(pred,target):
    err=(pred.float()-target.to(DEV).float()).abs();return (err*mask).sum()/(mask.sum()*err.shape[0]*err.shape[1])

def pair_backward(d,j,t0,t1,weight):
    # At unchanged parameters, each partial derivative uses the other prediction as a constant.
    # Two backwards accumulate the exact joint gradient without retaining two U-Net graphs.
    a=d['audio']['aligned'];z=d['z'];t0=t0.to(DEV);t1=t1.to(DEV)
    with torch.no_grad():
        p0=prediction(z,a[j:j+1]);p1=prediction(z,a[j+1:j+2]);rec=(loss_fn(p0,t0)+loss_fn(p1,t1))/2;tdc=loss_fn(p1-p0,t1-t0)
        assert torch.isfinite(rec) and torch.isfinite(tdc)
    for q,t,other,expected in ((0,t0,p1,p0),(1,t1,p0,p1)):
        pred=prediction(z,a[j+q:j+q+1]);assert torch.allclose(pred.detach(),expected,atol=1e-5,rtol=1e-5),'Pair recomputation mismatch'
        change=other-pred if q==0 else pred-other
        term=0.5*loss_fn(pred,t)+weight*loss_fn(change,t1-t0)
        term.backward();del pred,change,term
    return float(rec+weight*tdc),float(rec),float(tdc)


cfg=json.loads((OUT/"r7_config.json").read_text())
cohort=json.loads((OUT/"approved_cohort.json").read_text())
mode=cfg["mode"];fps=25
mask=torch.zeros((1,1,32,32),device=DEV,dtype=torch.float32);mask[:,:,16:,:]=1

@torch.no_grad()
def full_landmarks(img):
    result=merge_data_samples(inference_topdown(pose_model,img)).pred_instances
    pts=np.asarray(result.keypoints)[0,23:91].astype(np.float64)
    scores=np.asarray(result.keypoint_scores)[0,23:91]
    assert pts.shape==(68,2) and np.isfinite(pts).all()
    assert min(scores[np.r_[27:30,36:48,48:68]])>=.3,"Low-confidence landmarks"
    return pts
IDX=np.array([27,28,29,36,39,42,45])
def align_target(frame,ref,ref_pts,box):
    M,err=similarity(landmarks(frame),ref_pts)
    warped=cv2.warpAffine(frame,M,(ref.shape[1],ref.shape[0]),flags=cv2.INTER_LINEAR,borderMode=cv2.BORDER_REFLECT_101)
    valid=cv2.warpAffine(np.ones(frame.shape[:2],np.uint8),M,(ref.shape[1],ref.shape[0]),flags=cv2.INTER_NEAREST)
    x1,y1,x2,y2=box
    assert valid[y1:y2,x1:x2].mean()>=.98
    return warped,valid
def selected_frames(path,indices):
    cap=cv2.VideoCapture(str(path));result={};needed=set(indices);j=0
    while needed:
        ok,frame=cap.read()
        if not ok:break
        if j in needed:result[j]=frame;needed.remove(j)
        j+=1
    cap.release()
    assert not needed,f"Missing frame indices in {path}: {sorted(needed)}"
    return result

def prepare_speaker(r):
    k=r["speaker_key"];d=OUT/"media"/k
    ref=cv2.imread(str(d/"reference.png"));assert ref is not None
    coords,_=get_landmark_and_bbox([str(d/"reference.png")],0)
    assert len(coords)==1 and tuple(coords[0])!=tuple(coord_placeholder)
    x1,y1,x2,y2=map(int,coords[0]);box=(x1,y1,x2,min(y2+10,ref.shape[0]))
    assert 0<=x1<x2<=ref.shape[1] and 0<=y1<box[3]
    refpts=landmarks(ref);seed();zz=vae.get_latents_for_unet(crop(ref,box)).detach().cpu()
    assert zz.shape==(1,8,32,32)
    finite(k+"/reference_latent",zz)
    aud=prompts(d/"support.wav")
    pool=[]
    # One adjacent pair per second of support. Same ordered sample pool per arm.
    starts=list(range(8,len(aud)-10,25))
    frames=selected_frames(d/"support.mp4",[j+q for j in starts for q in (0,1)])
    for j in starts:
        try:
            t=[]
            for q in (0,1):
                w,_=align_target(frames[j+q],ref,refpts,box)
                t.append(target_latent(crop(w,box)))
            pool.append((j,t[0],t[1]))
        except Exception as e:
            raise RuntimeError(f"Support geometry failure {k} frame {j}: {e}")
    assert len(pool)>=int(cfg["support_sec"])-2
    queries=[]
    for name in ("query1","query2"):
        a=prompts(d/(name+".wav"))
        js=list(range(8,len(a)-8,12))
        frames=selected_frames(d/(name+".mp4"),js)
        targets=[]
        for j in js:
            w,valid=align_target(frames[j],ref,refpts,box)
            # Real query is used ONLY as evaluation target; never in generator conditioning.
            pts=full_landmarks(w)
            targets.append((j,w,valid,pts))
        assert len(targets)>=10
        queries.append(dict(name=name,audio=a,targets=targets))
    return dict(z=zz,ref=ref,box=box,audio={"aligned":aud},pool=pool,queries=queries)

def metric(x,y):
    assert x.shape==y.shape
    x=x.astype(np.float64)/255.;y=y.astype(np.float64)/255.
    mse=float(np.mean((x-y)**2))
    return dict(mse=mse,psnr_db=None if mse==0 else float(-10*np.log10(mse)),identical=(mse==0),ssim=float(structural_similarity(x,y,data_range=1.0,channel_axis=2,gaussian_weights=True,sigma=1.5,use_sample_covariance=False)))
def geom_error(g,r):
    M,_=similarity(g[IDX].astype(np.float32),r[IDX].astype(np.float32))
    g=g@M[:,:2].T+M[:,2]
    eye=float(np.linalg.norm(r[36:42].mean(0)-r[42:48].mean(0)))
    assert eye>1
    return float(np.linalg.norm(g[48:68]-r[48:68],axis=1).mean()/eye)

scores=[];trainlogs=[];effects=[]
@torch.no_grad()
def evaluate(k,d,arm):
    x1,y1,x2,y2=d["box"]
    for q in d["queries"]:
        for j,real,valid,pts in q["targets"]:
            check()
            raw=prediction(d["z"],q["audio"][j:j+1]);assert torch.isfinite(raw).all()
            pix=vae.vae.decode((raw/vae.scaling_factor).to(vae.vae.dtype)).sample
            assert torch.isfinite(pix).all()
            patch=((pix/2+.5).clamp(0,1).permute(0,2,3,1).float().cpu().numpy()*255).round().astype("uint8")[0,...,::-1]
            patch=cv2.resize(patch,(x2-x1,y2-y1))
            gen=get_image(d["ref"].copy(),patch,[x1,y1,x2,y2],mode="jaw",fp=fp)
            gpts=full_landmarks(gen)
            # Real mouth ROI fixed across all methods; used only for scoring.
            m=pts[48:68]; pad=max(8,int(np.ptp(m[:,0])*.20))
            xa=max(x1,int(m[:,0].min())-pad);xb=min(x2,int(m[:,0].max())+pad+1)
            ya=max(y1,int(m[:,1].min())-pad);yb=min(y2,int(m[:,1].max())+pad+1)
            assert xb-xa>=11 and yb-ya>=11 and valid[ya:yb,xa:xb].all()
            # Face crop and mouth ROI, reference-aligned, not external benchmark-equivalent.
            face=metric(gen[y1:y2,x1:x2],real[y1:y2,x1:x2])
            mouth=metric(gen[ya:yb,xa:xb],real[ya:yb,xa:xb])
            rec=dict(speaker=k,query=q["name"],frame=int(j),arm=arm,nmle=geom_error(gpts,pts),**{"face_"+n:v for n,v in face.items()},**{"mouth_"+n:v for n,v in mouth.items()})
            scores.append(rec)
            # Save representative exact lossless images, not cherry-picked.
            if j==q["targets"][0][0]:
                p=OUT/"examples"/k/q["name"]/arm;p.mkdir(parents=True,exist_ok=True)
                assert cv2.imwrite(str(p/"generated.png"),gen)
                assert cv2.imwrite(str(p/"real_aligned.png"),real)
                assert cv2.imwrite(str(p/"enrollment.png"),d["ref"])
        save("frame_metrics.json",scores)
    print("Scored",k,arm,flush=True)

# Prepare and evaluate one speaker at a time. Pose/Whisper GPU footprint is
# retained only while preparing the current speaker; free it before backprop.
# Whisper/pose restored as needed for subsequent speakers.
for r in cohort:
    if r["speaker_key"]!="dev03": continue
    check();k=r["speaker_key"]
    whisper.to(DEV);pose_model.to(DEV)
    d=prepare_speaker(r)
    whisper.to("cpu");pose_model.to("cpu");torch.cuda.empty_cache()
    # Probe frozen deterministic output and zero adapters before any optimization.
    pj=d["pool"][0][0];pa=d["audio"]["aligned"][pj:pj+1]
    with torch.no_grad():
        before=prediction(d["z"],pa).detach()
        repeat=prediction(d["z"],pa)
        assert torch.allclose(before,repeat,atol=1e-5,rtol=1e-5)
    pose_model.to(DEV)
    evaluate(k,d,"frozen")
    pose_model.to("cpu");torch.cuda.empty_cache()
    if mode=="FROZEN":continue
    # Prospective amendment: original historical comparison is recorded, not waived retroactively.
    prior=json.loads((OUT/"frozen_prior_metrics.json").read_text())
    first=list(scores)
    assert len(first)==32
    save("extension_frozen_A.json",first)
    scores.clear()
    pose_model.to(DEV)
    evaluate(k,d,"frozen")
    pose_model.to("cpu");torch.cuda.empty_cache()
    second=list(scores)
    save("extension_frozen_B.json",second)
    keys=lambda x:(x["speaker"],x["query"],x["frame"])
    fields=("nmle","face_mse","mouth_mse","face_ssim","mouth_ssim")
    def compare(left,right):
        a={keys(x):x for x in left};b={keys(x):x for x in right}
        assert len(a)==len(left)==len(b)==len(right)==32 and set(a)==set(b)
        return {f:dict(max_abs=max(abs(a[k][f]-b[k][f]) for k in a),violations=sum(abs(a[k][f]-b[k][f])>1e-5 for k in a)) for f in fields}
    same=compare(first,second)
    hist=compare([x for x in prior if x["speaker"]==k],second)
    save("extension_replay_gate.json",dict(within_run=same,historical=hist,original_gate_remains_failed=True,tolerance=1e-5,within_run_pass=all(v["violations"]==0 for v in same.values())))
    assert all(v["violations"]==0 for v in same.values()),"Prospective within-run replay gate failed; no training"
    # Use second frozen evaluation as the matched comparator for this extension.
    experiments=[]
    if cfg["dose_axis"]=="optimization":
        experiments=[(lr,cfg["steps"],cfg["support_sec"]) for lr in cfg["lrs"]]
    else:
        experiments=[(cfg["fixed_lr"],[cfg["fixed_steps"]],sec) for sec in cfg["support_levels"]]
    arm=plan[1]
    for lr,steps,sec in experiments:
        seed();handles=install(arm)
        try:
            with torch.no_grad():assert torch.allclose(prediction(d["z"],pa),before,atol=1e-5,rtol=1e-5)
            params=[p for p in unet.parameters() if p.requires_grad];assert sum(p.numel() for p in params)==64000
            opt=torch.optim.AdamW(params,lr=lr,weight_decay=0)
            pool=[p for p in d["pool"] if (p[0]+1)/25<sec]
            assert pool
            rng=np.random.default_rng(SEED);schedule=[]
            while len(schedule)<max(steps):schedule.extend([pool[int(i)] for i in rng.permutation(len(pool))])
            for i,(j,t0,t1) in enumerate(schedule[:max(steps)],1):
                check();opt.zero_grad(set_to_none=True)
                total,rec,tdc=pair_backward(d,j,t0,t1,0.0)
                norm=torch.nn.utils.clip_grad_norm_(params,1.0,error_if_nonfinite=True)
                assert float(norm)>0
                opt.step()
                trainlogs.append(dict(speaker=k,lr=lr,support_seconds=sec,step=i,frame=j,loss=total,grad_norm=float(norm)))
                if i%16==0 or i in steps:save("train_trace.json",trainlogs);print(k,lr,sec,i,total,flush=True)
                if i in steps:
                    label=f"lora_lr{lr:.0e}_s{i}_sec{sec:g}"
                    state=capture(handles)
                    with torch.no_grad():after=prediction(d["z"],pa).detach().clone()
                    change=float((after-before).abs().max())
                    effect_floor=max(1e-5,10*float((repeat-before).abs().max()))
                    ck=OUT/"checkpoints"/f"{k}__{label}.pt"
                    assert not ck.exists()
                    torch.save(dict(speaker=k,arm=arm,state=state,seed=SEED,updates=i,lr=lr,support_seconds=sec,backbone_commit=cfg["backbone_commit"],model_hashes=json.loads((OUT/"model_hashes.json").read_text()),protocol_sha256=cfg["protocol_sha256"],extension_amendment_sha256=cfg["extension_amendment_sha256"]),ck)
                    # Verify stored state by loading into independent wrappers; preserve current optimizer.
                    remove(handles);fresh=install(arm)
                    try:
                        load_adapters(fresh,torch.load(ck,map_location="cpu",weights_only=True)["state"])
                        with torch.no_grad():assert torch.allclose(prediction(d["z"],pa),after,atol=1e-5,rtol=1e-5)
                    finally:
                        remove(fresh)
                        for owner,leaf,base,ad in handles.values():setattr(owner,leaf,ad)
                    effects.append(dict(speaker=k,arm=label,change=change,threshold=effect_floor,passed=change>effect_floor,checkpoint=ck.name))
                    save("adapter_effects.json",effects)
                    pose_model.to(DEV)
                    evaluate(k,d,label)
                    pose_model.to("cpu");torch.cuda.empty_cache()
        finally:
            remove(handles);del handles;torch.cuda.empty_cache()
save("training_complete.json",dict(status="development_metrics_complete",mode=mode,optimizer_updates=len(trainlogs),frames=len(scores),federation=False,syncnet_evaluated=False,confirmatory=False))
