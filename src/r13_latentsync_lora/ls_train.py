"""LatentSync 1.5 personalization with the R7.13 adapter. Objective: LatentSync's own denoising reconstruction loss
(epsilon MSE on latents, mixed noise alpha 1, uniform timesteps), no SyncNet, LPIPS, TREPA or any AV-expert loss.
Inputs mirror inference on a static enrollment video: gt = affine-aligned support frames, masked = gt * fixed mask,
ref = the enrollment ref.png crop for all 16 frames, audio = whisper chunks of the support audio.
FP32 everywhere (inference also runs FP32 on a T4), gradient checkpointing, AdamW 1e-4, clip 1.0.
Window starts range(8, F-16-8, 25) cycled in seed-specific permutations, as in the R7.13 support schedule."""
import sys, os, json, time, math, random, hashlib, argparse
sys.path.insert(0, os.getcwd())  # run as a script from the LatentSync repo root; the script's own folder is not the repo
import numpy as np, torch, torch.nn.functional as F
from omegaconf import OmegaConf
from einops import rearrange
from diffusers import AutoencoderKL, DDIMScheduler
from latentsync.models.unet import UNet3DConditionModel
from latentsync.whisper.audio2feature import Audio2Feature
from latentsync.utils.image_processor import ImageProcessor, load_fixed_mask
from latentsync.utils.util import read_video
ap=argparse.ArgumentParser();ap.add_argument("--pkg");ap.add_argument("--support_video");ap.add_argument("--support_audio");ap.add_argument("--ref")
ap.add_argument("--seed",type=int);ap.add_argument("--updates",type=int);ap.add_argument("--out");ap.add_argument("--save_adapter",default="")
ap.add_argument("--config",default="configs/unet/stage2.yaml");a=ap.parse_args()
sys.path.insert(0,a.pkg);import ls_lora
def seed_all(s):random.seed(s);np.random.seed(s);torch.manual_seed(s);torch.cuda.manual_seed_all(s)
dev="cuda";dt=torch.float32;rec=dict(seed=a.seed,updates=a.updates,config=a.config,precision="FP32",device=torch.cuda.get_device_name(0))
cfg=OmegaConf.load(a.config);NF=cfg.data.num_frames;R=cfg.data.resolution;assert (NF,R)==(16,256)
t0=time.monotonic()
mask_image=load_fixed_mask(R,cfg.data.mask_image_path);ip=ImageProcessor(R,device="cuda",mask_image=mask_image)
frames=read_video(a.support_video,use_decord=False);faces=[]
for fr in frames: f,_,_=ip.affine_transform(fr);faces.append(f)
faces=torch.stack(faces);rec["support_frames"]=int(len(faces))
ipr=ImageProcessor(R,device="cuda",mask_image=mask_image);ref_img=read_video(a.ref,use_decord=False)[0]  # static enrollment video, read exactly as inference reads it
ref_face,_,_=ipr.affine_transform(ref_img)
ae=Audio2Feature(model_path="checkpoints/whisper/tiny.pt",device="cuda",num_frames=NF,audio_feat_length=cfg.data.audio_feat_length)
chunks=ae.feature2chunks(feature_array=ae.audio2feat(a.support_audio),fps=25);rec["audio_chunks"]=len(chunks)
Fn=min(len(faces),len(chunks));starts=list(range(8,Fn-NF-8,25));rec["window_starts"]=len(starts);rec["preprocess_seconds"]=time.monotonic()-t0
vae=AutoencoderKL.from_pretrained("stabilityai/sd-vae-ft-mse",torch_dtype=dt).to(dev);vae.config.scaling_factor=0.18215;vae.config.shift_factor=0;vae.requires_grad_(False)
sched=DDIMScheduler.from_pretrained("configs");assert sched.config.prediction_type=="epsilon"
unet,_=UNet3DConditionModel.from_pretrained(OmegaConf.to_container(cfg.model),"checkpoints/latentsync_unet.pt",device="cpu")
unet=unet.to(dev,dtype=dt);h=ls_lora.install(unet,a.seed);unet.enable_gradient_checkpointing();unet.train()
base={n:p for n,p in unet.named_parameters() if not p.requires_grad};probe=[(n,p.detach().flatten()[:64].clone()) for n,p in list(base.items())[::97]]
params=[p for p in unet.parameters() if p.requires_grad];rec["trainable_parameters"]=sum(p.numel() for p in params)
opt=torch.optim.AdamW(params,lr=1e-4,betas=(0.9,0.999),eps=1e-8,weight_decay=0)
@torch.no_grad()
def enc(x):return (vae.encode(x.to(dev,dt)).latent_dist.sample()-vae.config.shift_factor)*vae.config.scaling_factor
ref_pix,_,_=ipr.prepare_masks_and_masked_images(ref_face[None].repeat(NF,1,1,1),affine_transform=False)
seed_all(a.seed);order=[];losses=[];times=[];trace=[];alpha=cfg.run.mixed_noise_alpha
rng=random.Random(a.seed);torch.cuda.reset_peak_memory_stats()
for step in range(a.updates):
    if not order: order=starts[:];rng.shuffle(order)
    s=order.pop();t1=time.monotonic()
    gt,masked,masks=ip.prepare_masks_and_masked_images(faces[s:s+NF],affine_transform=False)
    gl=rearrange(enc(gt),"(b f) c h w -> b c f h w",f=NF);ml=rearrange(enc(masked),"(b f) c h w -> b c f h w",f=NF);rl=rearrange(enc(ref_pix),"(b f) c h w -> b c f h w",f=NF)
    mk=rearrange(F.interpolate(masks.to(dev,dt),size=R//8),"(b f) c h w -> b c f h w",f=NF)
    sh=torch.randn_like(gl)*(alpha**2/(1+alpha**2))**0.5;sh=sh[:,:,0:1].repeat(1,1,NF,1,1);noise=torch.randn_like(gl)*(1/(1+alpha**2))**0.5+sh
    ts=torch.randint(0,sched.config.num_train_timesteps,(1,),device=dev).long();noisy=sched.add_noise(gl,noise,ts)
    audio=torch.stack(chunks[s:s+NF])[None].to(dev,dt)
    pred=unet(torch.cat([noisy,mk,ml,rl],dim=1),ts,encoder_hidden_states=audio).sample
    loss=F.mse_loss(pred.float(),noise.float());assert torch.isfinite(loss)
    opt.zero_grad(set_to_none=True);loss.backward()
    if step==0:
        rec["first_step_grad_norms"]={"A":float(sum(ad.A.grad.norm()**2 for ad in h.values())**0.5),"B":float(sum(ad.B.grad.norm()**2 for ad in h.values())**0.5)}
        rec["frozen_params_with_grad"]=sum(1 for p in base.values() if p.grad is not None)
    torch.nn.utils.clip_grad_norm_(params,1.0);opt.step();torch.cuda.synchronize()
    losses.append(float(loss));times.append(time.monotonic()-t1);trace.append(dict(step=step,start=s,timestep=int(ts),loss=float(loss)))
rec.update(loss_first=losses[0],loss_last=losses[-1],seconds_per_update_median=float(np.median(times)),seconds_per_update_max=float(max(times)),
           peak_memory_gib=torch.cuda.max_memory_allocated()/2**30,peak_reserved_gib=torch.cuda.max_memory_reserved()/2**30,
           frozen_base_unchanged=all(torch.equal(p.detach().flatten()[:64],v) for (n,v),p in zip(probe,[base[n] for n,_ in probe])),
           adapter_B_norm=float(sum(ad.B.norm()**2 for ad in h.values())**0.5),total_seconds=time.monotonic()-t0)
if a.save_adapter: torch.save(ls_lora.state(h),a.save_adapter);rec["adapter_sha256"]=hashlib.sha256(open(a.save_adapter,"rb").read()).hexdigest()
rec["trace"]=trace;json.dump(rec,open(a.out,"w"),indent=2);print(json.dumps({k:v for k,v in rec.items() if k!="trace"}),flush=True)
