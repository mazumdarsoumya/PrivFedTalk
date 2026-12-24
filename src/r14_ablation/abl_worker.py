"""R14 ablation generation (MuseTalk 1.5, seed 42). Same historical functions, model, data and renderer as R7.13; one factor changed per arm.
No real query video is read by this worker."""
import os,sys,json,time,math,hashlib,subprocess,random,ast,traceback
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
from skimage.metrics import structural_similarity
package,work,OUT,private=map(Path,sys.argv[1:5]); speakers=json.loads(sys.argv[5]); deadline=time.monotonic()+int(sys.argv[6]); OUT.mkdir(parents=True,exist_ok=True)
protocol=json.loads((package/'protocol.json').read_text()); DEV=torch.device('cuda:0');DT=torch.float32;SEED=1234
assert torch.__version__=='2.0.1+cu118' and torch.cuda.device_count()==1 and 'T4' in torch.cuda.get_device_name(0)
assert os.environ.get('CUBLAS_WORKSPACE_CONFIG')==':4096:8'
torch.set_num_threads(4);cv2.setNumThreads(1);torch.use_deterministic_algorithms(True,warn_only=False);torch.backends.cudnn.benchmark=False;torch.backends.cudnn.deterministic=True;torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
historical=package/'historical_r7/source/r723_extension.py'; assert hashlib.sha256(historical.read_bytes()).hexdigest()==protocol['implementation_hashes']['historical_r7/source/r723_extension.py']
# Reuse exact original function/class bodies, not the old top-level experiments.
needed={'check','save','seed','Adapter','install','remove','capture','load_adapters','landmarks','similarity','prompts','target_latent','crop','prediction','loss_fn','pair_backward','full_landmarks','align_target','selected_frames','metric','geom_error'}
tree=ast.parse(historical.read_text()); nodes=[n for n in tree.body if isinstance(n,(ast.FunctionDef,ast.ClassDef)) and n.name in needed]; assert {n.name for n in nodes}==needed
exec(compile(ast.Module(body=nodes,type_ignores=[]),str(historical),'exec'),globals())
IDX=np.array([27,28,29,36,39,42,45]);mask=torch.zeros((1,1,32,32),device=DEV,dtype=DT);mask[:,:,16:,:]=1
seed(1234);vae,wrapper,pe=load_all_model(unet_model_path='models/musetalkV15/unet.pth',unet_config='models/musetalkV15/musetalk.json',vae_type='sd-vae',device=DEV)
unet=wrapper.model.to(DEV,DT).eval().requires_grad_(False);vae.vae=vae.vae.to(DEV,DT).eval().requires_grad_(False);pe=pe.to(DEV,DT).eval().requires_grad_(False)
whisper=WhisperModel.from_pretrained('models/whisper').to(DEV,DT).eval().requires_grad_(False);processor=AudioProcessor(feature_extractor_path='models/whisper');fp=FaceParsing(left_cheek_width=90,right_cheek_width=90)
base_params=list(unet.parameters());versions=[p._version for p in base_params];assert all(not p.requires_grad for p in base_params)
plan=json.loads((package/'historical_r7/adapter_plan.json').read_text())[1];ALL=[n for n,m in unet.named_modules() if n.endswith('attn2.to_out.0') and isinstance(m,nn.Linear) and m.in_features==m.out_features];assert len(ALL)==16,len(ALL)
assert [[n,unet.get_submodule(n).in_features,unet.get_submodule(n).out_features] for n in ALL[-10:]]==plan['modules'] and plan['trainable_parameters']==64000
ABL=json.loads(Path(os.environ['R14_ABLATION']).read_text())
def make_arm(rank,layers):
    mods=[[n,unet.get_submodule(n).in_features,unet.get_submodule(n).out_features] for n in ALL[-layers:]];return dict(name=f'lora_r{rank}_l{layers}',kind='lora',layers=layers,rank=rank,tdc_weight=0.0,modules=mods,trainable_parameters=sum(rank*(i+o) for _,i,o in mods))
assert make_arm(4,10)['modules']==plan['modules'] and make_arm(4,10)['trainable_parameters']==64000
save('environment.json',dict(device=torch.cuda.get_device_name(0),visible_gpu=os.environ.get('CUDA_VISIBLE_DEVICES'),torch=torch.__version__,cuda=torch.version.cuda,precision='FP32',cudnn=torch.backends.cudnn.version(),speaker_ids=speakers))
train=[];effects=[];renders=[]; failures=[]
def sha(p):
 h=hashlib.sha256()
 with open(p,'rb') as f:
  for b in iter(lambda:f.read(1<<20),b''):h.update(b)
 return h.hexdigest()
@torch.no_grad()
def render(sp,q,d,a,label):
    check();dst=private/'renders'/sp/q/(label+'.mkv');dst.parent.mkdir(parents=True,exist_ok=True);tmp=dst.with_suffix('.partial.mkv')
    x1,y1,x2,y2=d['box']; proc=subprocess.Popen(['ffmpeg','-nostdin','-y','-v','error','-f','rawvideo','-pix_fmt','bgr24','-s','512x512','-r','25','-i','pipe:0','-an','-c:v','ffv1','-pix_fmt','bgr0','-threads','2',str(tmp)],stdin=subprocess.PIPE)
    try:
        assert len(a)==200,('query prompt count',sp,q,len(a))
        for j in range(200):
            check();raw=prediction(d['z'],a[j:j+1]);assert torch.isfinite(raw).all()
            pix=vae.vae.decode((raw/vae.scaling_factor).to(vae.vae.dtype)).sample;assert torch.isfinite(pix).all()
            patch=((pix/2+.5).clamp(0,1).permute(0,2,3,1).float().cpu().numpy()*255).round().astype('uint8')[0,...,::-1]
            patch=cv2.resize(patch,(x2-x1,y2-y1));gen=get_image(d['ref'].copy(),patch,[x1,y1,x2,y2],mode='jaw',fp=fp)
            assert gen.shape==(512,512,3) and gen.dtype==np.uint8;proc.stdin.write(np.ascontiguousarray(gen).tobytes())
        proc.stdin.close();assert proc.wait(timeout=120)==0
        info=json.loads(subprocess.check_output(['ffprobe','-v','error','-count_frames','-select_streams','v:0','-show_entries','stream=nb_read_frames,width,height,r_frame_rate','-of','json',str(tmp)]))['streams'][0]
        assert (int(info['nb_read_frames']),info['width'],info['height'],info['r_frame_rate'])==(200,512,512,'25/1'),info
        tmp.replace(dst);renders.append(dict(speaker=sp,query=q,arm=label,relative_path=str(dst.relative_to(private)),sha256=sha(dst),frames=200));save('renders.json',renders)
    finally:
        if proc.poll() is None:proc.kill();proc.wait()
        tmp.unlink(missing_ok=True)

def train_run(sp,d,run,pool_all):
    """One training run on support only; returns {arm_label: checkpoint path} for the requested snapshots."""
    global SEED
    SEED=ABL['seed'];arm=make_arm(run['rank'],run['layers']);pool=[x for x in pool_all if x[0]+1<run['support_seconds']*25];assert len(pool)>=10,len(pool)
    seed(SEED);handles=install(arm);out={}
    try:
        params=[p for p in unet.parameters() if p.requires_grad];assert sum(p.numel() for p in params)==arm['trainable_parameters']
        opt=torch.optim.AdamW(params,lr=.0001,betas=(.9,.999),eps=1e-8,weight_decay=0);rng=np.random.default_rng(SEED);schedule=[];N=max(run['snapshots'])
        while len(schedule)<N:schedule.extend([pool[int(i)] for i in rng.permutation(len(pool))])
        for i,(j,t0,t1) in enumerate(schedule[:N],1):
            check();opt.zero_grad(set_to_none=True);total,rec,tdc=pair_backward(d,j,t0,t1,run['tdc_weight']);norm=torch.nn.utils.clip_grad_norm_(params,1.0,error_if_nonfinite=True);assert float(norm)>0;opt.step()
            train.append(dict(speaker=sp,run=run['name'],step=i,frame=j,loss=total,rec=rec,tdc=tdc,grad_norm=float(norm)))
            if i%64==0:save('train_trace.json',train);print(sp,run['name'],i,round(total,4),flush=True)
            if i in run['snapshots']:
                label=run['snapshots'][i];ck=private/'checkpoints'/f'{sp}_{label}.pt';ck.parent.mkdir(exist_ok=True)
                torch.save(dict(speaker=sp,arm_label=label,run=run['name'],seed=SEED,updates=i,support_pairs=len(pool),state=capture(handles),arm=arm),ck)
                out[label]=(ck,arm);effects.append(dict(speaker=sp,arm=label,updates=i,support_pairs=len(pool),trainable_parameters=arm['trainable_parameters'],sha256=sha(ck)));save('adapter_effects.json',effects)
    finally:remove(handles);torch.cuda.empty_cache()
    return out
def render_with(sp,d,queries,label,ck,arm):
    handles=install(arm)
    try:
        load_adapters(handles,torch.load(ck,map_location='cpu',weights_only=True)['state'])
        for q,a in queries.items():render(sp,q,d,a,label)
    finally:remove(handles);torch.cuda.empty_cache()
ctx={};trained={}
for sp in speakers:
    try:
        check();sd=work/'training_media'/sp;ref=cv2.imread(str(sd/'ref.png'));assert ref is not None and ref.shape==(512,512,3)
        whisper.to(DEV);pose_model.to(DEV);coords,_=get_landmark_and_bbox([str(sd/'ref.png')],0);assert len(coords)==1 and tuple(coords[0])!=tuple(coord_placeholder)
        x1,y1,x2,y2=map(int,coords[0]);box=(x1,y1,x2,min(y2+10,512));assert 0<=x1<x2<=512 and 0<=y1<box[3]
        refpts=landmarks(ref);seed(1234);zz=vae.get_latents_for_unet(crop(ref,box)).detach().cpu();assert zz.shape==(1,8,32,32) and torch.isfinite(zz).all()
        aud=prompts(sd/'support.wav');assert len(aud)==1500,('support prompt count',len(aud));starts=list(range(8,len(aud)-10,25));frames=selected_frames(sd/'support.mkv',[j+q for j in starts for q in (0,1)]);pool=[]
        for j in starts:
            ts=[]
            for k in (0,1):
                w_,_=align_target(frames[j+k],ref,refpts,box);t=target_latent(crop(w_,box));assert torch.isfinite(t).all();ts.append(t)
            pool.append((j,*ts))
        assert len(pool)==60
        queries={q:prompts(sd/(q+'.wav')) for q in ABL['queries'] if (sd/(q+'.wav')).is_file()};assert all(len(a)==200 for a in queries.values());whisper.to('cpu');pose_model.to('cpu');torch.cuda.empty_cache()
        d=dict(z=zz,ref=ref,box=box,audio={'aligned':aud},pool=pool);ctx[sp]=(d,queries)
        ck={}
        for run in ABL['runs']:ck.update(train_run(sp,d,dict(run,snapshots={int(k):v for k,v in run['snapshots'].items()}),pool))
        trained[sp]=ck
        for label,(c,arm) in ck.items():render_with(sp,d,queries,label,c,arm)
    except Exception as e:
        failures.append(dict(speaker=sp,error=repr(e),traceback=traceback.format_exc()));save('failures.json',failures);print(traceback.format_exc(),flush=True)
    finally:save('train_trace.json',train);save('renders.json',renders);save('adapter_effects.json',effects);save('failures.json',failures)
# Specificity control: each speaker rendered with the reference-recipe adapter of another speaker in this lane (cyclic).
lane=[s for s in speakers if s in trained]
for i,sp in enumerate(lane):
    other=lane[(i+1)%len(lane)]
    try:
        c,arm=trained[other][ABL['reference_label']];d,queries=ctx[sp];render_with(sp,d,queries,'xspk',c,arm)
        effects.append(dict(speaker=sp,arm='xspk',adapter_from=other));save('adapter_effects.json',effects)
    except Exception as e:
        failures.append(dict(speaker=sp,arm='xspk',error=repr(e),traceback=traceback.format_exc()));save('failures.json',failures)
save('train_trace.json',train);save('renders.json',renders);save('adapter_effects.json',effects);save('failures.json',failures)
save('status.json',dict(speakers=speakers,optimizer_updates=len(train),adapters=len(effects),renders=len(renders),failures=len(failures)))
