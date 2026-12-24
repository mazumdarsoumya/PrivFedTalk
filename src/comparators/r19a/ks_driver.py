"""KeySync batch driver. Released sampling code, one network on the GPU at a time (T4 memory)."""
import sys,json,time,os,functools,traceback
repo,tasks_file,outdir,deadline=sys.argv[1],sys.argv[2],sys.argv[3],float(sys.argv[4]); sys.argv=sys.argv[:1]
os.chdir(repo); sys.path.insert(0,repo)
import torch
_tl=torch.load
def _load(f,*a,**k):
    if isinstance(f,str) and f.endswith('_dub.pt'): k.update(map_location='cpu',mmap=True)
    return _tl(f,*a,**k)
torch.load=_load
import scripts.sampling.dubbing_pipeline_raw as d
C='pretrained_models/checkpoints/'
def swap(on,off):
    off.to('cpu'); torch.cuda.empty_cache(); on.to('cuda')
interp,_,nb=d.load_model('scripts/sampling/configs/interpolation.yaml','cpu',14,'latents',C+'interpolation_dub.pt')
key,_,nbk=d.load_model('scripts/sampling/configs/keyframe.yaml','cpu',14,'latents',C+'keyframe_dub.pt')
print('KS networks loaded on CPU',nb,nbk,flush=True)
if deadline<0: print('KS PREFLIGHT OK',flush=True); sys.exit(0)
_k,_i=d.sample_keyframes,d.sample_interpolation
def k2(m,*a,**k): swap(key,interp); return _k(m,*a,**k)
def i2(m,*a,**k): swap(interp,key); return _i(m,*a,**k)
d.sample_keyframes,d.sample_interpolation=k2,i2
hubert=d.HubertModel.from_pretrained('facebook/hubert-base-ls960').cuda()
wavlm=d.WavLM_wrapper(model_size='Base+',feed_as_frames=False,merge_type='None',model_path=C+'WavLM-Base+.pt').cuda()
vae=d.VaeWrapper('video'); lmk=d.LandmarksExtractor()
est=1500
for n,(sp,vid,aud) in enumerate(json.load(open(tasks_file))):
    if time.time()+est*1.1>deadline: print('KS deadline',flush=True); break
    t=time.time(); torch.cuda.reset_peak_memory_stats(); o=os.path.join(outdir,sp)
    # Argument values below are those of the released scripts/infer_raw.sh.
    d.sample(interp,key,video_path=vid,audio_path=aud,num_frames=14,resize_size=512,video_folder='videos',latent_folder='videos',
        landmark_folder='landmarks',audio_folder='audios',audio_emb_folder='audios',version='svd',fps_id=24,cond_aug=0.,seed=23,
        decoding_t=1,device='cuda',output_folder=o,strength=1.0,min_seconds=None,force_uc_zero_embeddings=['cond_frames','audio_emb'],
        chunk_size=2,overlap=1,add_zero_flag=True,n_batch=nb,n_batch_keyframes=nbk,extra_audio=None,compute_until=45,
        audio_emb_type='hubert',extra_naming='',what_mask='box',recompute=True,hubert_model=hubert,wavlm_model=wavlm,vae_model=vae,landmarks_model=lmk)
    est=time.time()-t
    print('KSDONE '+json.dumps(dict(speaker=sp,seconds=est,peak_gb=torch.cuda.max_memory_allocated()/2**30,path=os.path.join(o,os.path.basename(vid)))),flush=True)
    if n==0 and est>1500: print('KS too slow for the locked limit',flush=True); sys.exit(3)
