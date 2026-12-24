"""R19-A comparator generation on held-out speakers. MODE PREFLIGHT: CPU, no renders kept. MODE GEN: T4 x2."""
import os,sys,json,csv,time,shutil,subprocess,hashlib,threading,queue,zipfile,glob,traceback
from pathlib import Path
CFG=json.loads(Path(__file__).with_name('config.json').read_text())
MODE,T0=sys.argv[1],float(sys.argv[2]); assert MODE in ('PREFLIGHT','GEN')
DEADLINE=T0+CFG['deadline_seconds']; HERE=Path(__file__).resolve().parent
OUT=Path('/kaggle/working/PrivFedTalk_R19A_'+MODE); OUT.mkdir(parents=True,exist_ok=True)
W=Path('/kaggle/temp/pftr19'); shutil.rmtree(W,ignore_errors=True); W.mkdir(parents=True)
PRIV=W/'private'; PRIV.mkdir()
ENV=dict(os.environ,PYTHONDONTWRITEBYTECODE='1',PYTHONHASHSEED='42',MPLBACKEND='Agg',OMP_NUM_THREADS='2',MKL_NUM_THREADS='2',
         HF_HOME=str(W/'hf'),TORCH_HOME=str(W/'torch'),UV_LINK_MODE='hardlink')
for k in ('PYTHONHOME','PYTHONPATH','CUDA_VISIBLE_DEVICES'): ENV.pop(k,None)
LK=threading.Lock(); REC=[]; SETUP={}; READY={m:threading.Event() for m in ('wav2lip','sadtalker','videoretalking','latentsync15','keysync')}
def say(*a): print(f'[{(time.time()-T0)/60:6.1f} min]',*a,flush=True)
def sha(p):
    h=hashlib.sha256()
    with open(p,'rb') as f:
        for b in iter(lambda:f.read(1<<20),b''): h.update(b)
    return h.hexdigest()
def save(p,x): Path(p).write_text(json.dumps(x,indent=1)+'\n')
def cmd(a,log,env=ENV,cwd=None,timeout=3600):
    a=[str(x) for x in a]
    with open(log,'a') as f:
        f.write('\nCOMMAND '+' '.join(a)[:900]+'\n'); f.flush()
        subprocess.run(a,stdout=f,stderr=subprocess.STDOUT,env=env,cwd=cwd,check=True,timeout=timeout)
def fetch(urls,dst,want=None):
    dst=Path(dst); dst.parent.mkdir(parents=True,exist_ok=True)
    for u in urls:
        try:
            subprocess.run(['curl','-fsSL','--retry','3','-o',str(dst),u],check=True,timeout=2400)
            if want is None or sha(dst)==want: return sha(dst)
        except Exception as e: say('download retry',u.split('/')[-1],repr(e)[:80])
    raise RuntimeError('download failed '+dst.name)
def venv(name,py):
    v=W/('v_'+name); cmd(['uv','venv','-q','--python',py,v],OUT/f'setup_{name}.log'); return v/'bin/python'
def pip(py,name,*a,timeout=3600): cmd(['uv','pip','install','--python',py,*a],OUT/f'setup_{name}.log',timeout=timeout)
def clone(name,url,commit):
    d=W/name; d.mkdir(); L=OUT/f'setup_{name}.log'
    for a in (['init','-q'],['fetch','-q','--depth','1',url,commit],['checkout','-q','--detach','FETCH_HEAD']): cmd(['git','-C',d,*a],L)
    assert subprocess.check_output(['git','-C',str(d),'rev-parse','HEAD'],text=True).strip()==commit
    return d
def probe(p):
    s=json.loads(subprocess.check_output(['ffprobe','-v','error','-count_frames','-select_streams','v:0','-show_entries','stream=nb_read_frames,width,height,avg_frame_rate','-of','json',str(p)],timeout=180))['streams'][0]
    return dict(frames=int(s['nb_read_frames']),width=s['width'],height=s['height'],avg_fps=s['avg_frame_rate'])
S3='s3fd-619a316812.pth'; S3H='619a31681264d3f7f7fc7a16a42cbbe8b23f31a256f75a366e5a1bcd59b33543'
S3U=['https://huggingface.co/chunyu-li/face-alignment/resolve/30a934a95e2f903250ecf929846a1ebc475c2b0f/'+S3,'https://www.adrianbulat.com/downloads/python-fan/'+S3]
CU118=['--index-url','https://download.pytorch.org/whl/cu118']; CU121=['--index-url','https://download.pytorch.org/whl/cu121']

def prepare():
    """Rebuild ref.png and aligned.wav exactly as the R15 runner did and compare the bytes."""
    p=sorted(glob.glob('/kaggle/input/**/private_cohort.csv',recursive=True)); assert p,'attach privfedtalk-r15-final-cohort'
    rows={r['speaker'][-3:]:r for r in csv.DictReader(open(p[0]))}; I=W/'inputs'; I.mkdir(); L=W/'media.log'; man=[]
    def one(s):
        r=rows[s]; src=r['source_path']
        if not os.path.exists(src): src=glob.glob('/kaggle/input/**/'+os.path.basename(src),recursive=True)[0]
        sp='HDTF_CONFIRM_'+s; ref,wav,vid=I/f'{sp}.png',I/f'{sp}.wav',I/f'{sp}.mp4'; en=I/f'{sp}_enroll.mkv'
        a=int(r['enrollment_start_frame']); f=['ffmpeg','-nostdin','-y','-v','error']
        vf=f'fps=25:start_time=0,trim=start_frame={a}:end_frame={a+50},setpts=PTS-STARTPTS,scale=512:512:force_original_aspect_ratio=decrease:flags=lanczos,pad=512:512:(ow-iw)/2:(oh-ih)/2:black,setsar=1'
        cmd(f+['-copyts','-i',src,'-map','0:v:0','-an','-vf',vf,'-frames:v','50','-fps_mode','passthrough','-c:v','ffv1','-pix_fmt','bgr0',en],L)
        cmd(f+['-i',en,'-vf','select=eq(n\\,25)','-frames:v','1',ref],L); en.unlink()
        b=int(r['query1_start_frame'])*640
        cmd(f+['-copyts','-i',src,'-map','0:a:0','-vn','-af',f'aresample=16000:async=0,atrim=start_sample={b}:end_sample={b+128000},asetpts=N/SR/TB','-ac','1','-ar','16000','-c:a','pcm_s16le',wav],L)
        cmd(f+['-loop','1','-i',ref,'-frames:v','200','-r','25','-c:v','libx264','-qp','0','-pix_fmt','yuv444p',vid],L)
        h=[sha(ref),sha(wav)]; return dict(speaker=sp,ref_sha256=h[0],audio_sha256=h[1],match=h==CFG['input_sha256'][s])
    from concurrent.futures import ThreadPoolExecutor
    with ThreadPoolExecutor(3) as ex: man=list(ex.map(one,CFG['speakers']))
    save(OUT/'input_manifest.json',man); bad=[m['speaker'] for m in man if not m['match']]
    say(f'inputs: {len(man)-len(bad)}/{len(man)} byte-identical to R15'); assert not bad,bad

def s_wav2lip():
    n='wav2lip'; d=clone(n,'https://github.com/Rudrabha/Wav2Lip.git','bac9a81e63ecc153202353372e5724b83d9e6322'); py=venv(n,'3.8')
    pip(py,n,'torch==2.0.1+cu118','torchvision==0.15.2+cu118',*CU118)
    pip(py,n,'numpy==1.23.5','librosa==0.9.2','opencv-python==4.9.0.80','tqdm','numba==0.57.1','scipy==1.10.1','setuptools==69.5.1')
    fetch(S3U,d/'face_detection/detection/sfd/s3fd.pth',S3H)
    c=[f for f in glob.glob('/kaggle/input/**/*',recursive=True) if 'wav2lip' in f.lower() and os.path.isfile(f) and os.path.getsize(f)>1e8]
    c=[f for f in c if sha(f)=='180cfd49d31d47f195d5bfc62830ffe2c40724b7bbbce6faadc73ac6ab1a3b8e']; assert c,'attach wav2lip-gan-checkpoint'
    (d/'checkpoints').mkdir(exist_ok=True); shutil.copyfile(c[0],d/'checkpoints/wav2lip_gan.pth')
    (W/'w2l_wrap.py').write_text("import sys,runpy,torch\n_o=torch.load\ndef _l(f,*a,**k):\n    try: return {'state_dict':torch.jit.load(f,map_location='cpu').state_dict()}\n    except Exception: return _o(f,*a,**k)\ntorch.load=_l\nr=sys.argv.pop(1);sys.path.insert(0,r);sys.argv[0]=r+'/inference.py'\nrunpy.run_path(sys.argv[0],run_name='__main__')\n")
    return py,d
def r_wav2lip(s,i,o,log,env):
    c=Path(o).parent/'cwd'; (c/'temp').mkdir(parents=True)
    cmd([s[0],W/'w2l_wrap.py',s[1],'--checkpoint_path',s[1]/'checkpoints/wav2lip_gan.pth','--face',i+'.mp4','--audio',i+'.wav','--outfile',o,'--fps','25','--nosmooth'],log,env,c,900)
def s_sadtalker():
    n='sadtalker'; d=clone(n,'https://github.com/OpenTalker/SadTalker.git','28b8dfc2ebed9a00238090e5d46329cb77643207'); py=venv(n,'3.10')
    pip(py,n,'torch==2.0.1+cu118','torchvision==0.15.2+cu118',*CU118)
    pip(py,n,'numpy==1.23.4','scipy==1.10.1','setuptools==69.5.1','wheel==0.43.0','pip==24.0')
    pip(py,n,'--no-build-isolation','face-alignment==1.3.5','imageio==2.19.3','imageio-ffmpeg==0.4.7','librosa==0.9.2','numba==0.57.1','resampy==0.3.1','pydub==0.25.1','kornia==0.6.8','tqdm==4.67.1','yacs==0.1.8','pyyaml==6.0.2','joblib==1.1.0','scikit-image==0.19.3','facexlib==0.3.0','gfpgan==1.3.8','basicsr==1.4.2','av==12.3.0','safetensors==0.4.5','opencv-python==4.9.0.80','Pillow==9.5.0')
    b='https://github.com/OpenTalker/SadTalker/releases/download/v0.0.2-rc/'
    for f in ('SadTalker_V0.0.2_512.safetensors','mapping_00109-model.pth.tar'): fetch([b+f],d/'checkpoints'/f)
    b='https://github.com/xinntao/facexlib/releases/download/v0.1.0/'
    for f in ('alignment_WFLW_4HG.pth','detection_Resnet50_Final.pth'): fetch([b+f],d/'gfpgan/weights'/f)
    (W/'sad_wrap.py').write_text("import os,sys,random,runpy,numpy as np,torch\nr=sys.argv.pop(1);sys.path.insert(0,r)\nrandom.seed(42);np.random.seed(42);torch.manual_seed(42);torch.cuda.manual_seed_all(42)\ntorch.backends.cudnn.benchmark=False\nsys.argv[0]=os.path.join(r,'inference.py')\nrunpy.run_path(sys.argv[0],run_name='__main__')\n")
    cmd([py,'-c','from src.utils.preprocess import CropAndExtract;from src.test_audio2coeff import Audio2Coeff;from src.facerender.animate import AnimateFromCoeff;print("OK")'],OUT/f'setup_{n}.log',cwd=d)
    return py,d
def r_sadtalker(s,i,o,log,env):
    r=Path(str(o)+'_dir'); r.mkdir()
    cmd([s[0],W/'sad_wrap.py',s[1],'--source_image',i+'.png','--driven_audio',i+'.wav','--result_dir',r,'--checkpoint_dir',s[1]/'checkpoints','--size','512','--preprocess','full','--batch_size','2','--pose_style','0','--expression_scale','1.0'],log,env,s[1],1500)
    c=list(r.glob('*.mp4')); assert len(c)==1,c; shutil.move(str(c[0]),o)
def s_videoretalking():
    n='videoretalking'; d=clone(n,'https://github.com/OpenTalker/video-retalking.git',CFG['vrt_commit']); py=venv(n,'3.8')
    pip(py,n,'torch==2.0.1+cu118','torchvision==0.15.2+cu118',*CU118)
    pip(py,n,'numpy==1.23.4','scipy==1.10.1','setuptools==69.5.1','wheel==0.43.0','Cython==0.29.36','numba==0.57.1')
    pip(py,n,'--no-build-isolation','basicsr==1.4.2','kornia==0.5.1','face-alignment==1.3.4','ninja','einops==0.4.1','facexlib==0.2.5','librosa==0.9.2','opencv-python==4.9.0.80','scikit-image==0.19.3','Pillow==9.5.0','tqdm','dlib-bin')
    b='https://github.com/vinthony/video-retalking/releases/download/v0.0.1/'
    for f in ('30_net_gen.pth','BFM.zip','DNet.pt','ENet.pth','expression.mat','face3d_pretrain_epoch_20.pth','GFPGANv1.3.pth','GPEN-BFR-512.pth','LNet.pth','ParseNet-latest.pth','RetinaFace-R50.pth','shape_predictor_68_face_landmarks.dat'): fetch([b+f],d/'checkpoints'/f)
    zipfile.ZipFile(d/'checkpoints/BFM.zip').extractall(d/'checkpoints/BFM')
    return py,d
def r_videoretalking(s,i,o,log,env):
    t=Path(o).parent.name
    cmd([s[0],'inference.py','--face',i+'.mp4','--audio',i+'.wav','--outfile',o,'--tmp_dir',t,'--re_preprocess'],log,env,s[1],1500)
def s_latentsync15():
    n='latentsync15'; d=clone(n,'https://github.com/bytedance/LatentSync.git','a229c3948406bc2cf6eaf4873e662e70c6a04746'); py=venv(n,'3.10')
    q=(d/'requirements.txt').read_text().replace('mediapipe==0.10.11','mediapipe>=0.10.11,<0.11'); (W/'ls_req.txt').write_text(q)
    pip(py,n,'-r',W/'ls_req.txt',timeout=5400)
    cmd([py,'-c',f"from huggingface_hub import hf_hub_download as h\nfor f in ('latentsync_unet.pt','whisper/tiny.pt'): h(repo_id='ByteDance/LatentSync-1.5',filename=f,local_dir={str(d/'checkpoints')!r})"],OUT/f'setup_{n}.log')
    assert sha(d/'checkpoints/latentsync_unet.pt')=='6440b49a7ccceff56cdc001f5f17605216337f5bbd66fa360139768926e23f51'
    return py,d
def r_latentsync15(s,i,o,log,env):
    cmd([s[0],'-m','scripts.inference','--unet_config_path','configs/unet/stage2.yaml','--inference_ckpt_path','checkpoints/latentsync_unet.pt','--inference_steps','20','--guidance_scale','1.5','--seed','42','--video_path',i+'.mp4','--audio_path',i+'.wav','--video_out_path',o,*(['--temp_dir',str(o)+'_tmp'] if CFG.get('ls_temp_dir') else [])],log,env,s[1],1800)
def s_keysync():
    n='keysync'; d=clone(n,'https://github.com/antonibigata/keysync.git','5e2503b171c6ddb4d88cd4cb9702347dcc4aa370'); py=venv(n,'3.11')
    pip(py,n,'torch==2.4.1','torchvision==0.19.1','torchaudio==2.4.1',*CU121)
    drop=tuple(CFG['ks_drop']); q=[l for l in (d/'requirements.txt').read_text().split() if not l.lower().startswith(drop)]; (W/'ks_req.txt').write_text('\n'.join(q)+'\n')
    pip(py,n,'setuptools==69.5.1','wheel','numpy==2.1.2','Cython'); pip(py,n,'--no-deps','-r',W/'ks_req.txt')
    pip(py,n,'--no-deps','--no-build-isolation','insightface==0.7.3'); pip(py,n,'--no-deps','face-alignment==1.4.1','xformers==0.0.28','onnxruntime==1.20.1')
    cmd([py,'-c',f"from huggingface_hub import hf_hub_download as h\nfor f in ('keyframe_dub.pt','interpolation_dub.pt','WavLM-Base+.pt'): h(repo_id='toninio19/keysync',filename='checkpoints/'+f,local_dir={str(d/'pretrained_models')!r})\nfrom transformers import HubertModel\nHubertModel.from_pretrained('facebook/hubert-base-ls960')\nimport torch\nfrom diffusers import AutoencoderKLTemporalDecoder as A\nA.from_pretrained('stabilityai/stable-video-diffusion-img2vid',subfolder='vae',torch_dtype=torch.float16,variant='fp16')\nimport face_alignment\nface_alignment.FaceAlignment(face_alignment.LandmarksType.TWO_D,device='cpu',face_detector='sfd')\nprint('OK')"],OUT/f'setup_{n}.log',cwd=d)
    return py,d
RUN=dict(wav2lip=r_wav2lip,sadtalker=r_sadtalker,videoretalking=r_videoretalking,latentsync15=r_latentsync15)
EST=dict(wav2lip=70,sadtalker=310,videoretalking=500,latentsync15=740)
def setup(m):
    try:
        t=time.time(); s=globals()['s_'+m](); cmd(['uv','pip','freeze','--python',s[0]],OUT/f'freeze_{m}.txt'); SETUP[m]=s; say('SETUP OK',m,round(time.time()-t),'s')
    except Exception as e: say('SETUP FAILED',m,repr(e)[:300]); say(*open(OUT/f'setup_{m}.log').read()[-1500:].splitlines()[-8:])
    READY[m].set()
def record(r):
    with LK:
        REC.append(r); save(OUT/'render_manifest.json',REC)
    say(r['model'],r['speaker'],'PASS' if r['valid'] else r.get('error','invalid')[:200],round(r['seconds']),'s')
def accept(m,sp,raw,sec,extra={}):
    r=dict(model=m,speaker=sp,query='query1',seconds=sec,valid=False,**extra)
    try:
        t=PRIV/'renders'/sp/'query1'/f'{m}.mp4'; t.parent.mkdir(parents=True,exist_ok=True); shutil.copyfile(raw,t); r.update(probe(t),relative_path=t.relative_to(PRIV).as_posix(),sha256=sha(t))
        r['valid']=190<=r['frames']<=210 and r['avg_fps']=='25/1' and r['width']==r['height']==512
        if not r['valid']: r['error']='native frame count, rate or size differs'
    except Exception as e: r['error']=repr(e)
    record(r)
FAIL={m:0 for m in RUN}
def worker(gpu,Q):
    env=dict(ENV,CUDA_VISIBLE_DEVICES=str(gpu))
    while True:
        try: s=Q.get_nowait()
        except queue.Empty: return
        sp='HDTF_CONFIRM_'+s
        for m in CFG['order']:
            READY[m].wait()
            if m not in SETUP or FAIL[m]>=2: continue
            if time.time()+EST[m]*1.05>DEADLINE: say('deadline skip',m,sp); continue
            d=W/'res'/m/sp; d.mkdir(parents=True); t=time.time()
            try:
                RUN[m](SETUP[m],str(W/'inputs'/sp),d/'out.mp4',OUT/f'log_{m}_{sp}.txt',env); accept(m,sp,d/'out.mp4',time.time()-t,dict(gpu=gpu)); EST[m]=max(60,time.time()-t)
            except Exception as e:
                record(dict(model=m,speaker=sp,query='query1',seconds=time.time()-t,valid=False,error=repr(e)[-250:],gpu=gpu))
                if not any(r['valid'] for r in REC if r['model']==m): FAIL[m]+=1
def keysync(Q):
    READY['keysync'].wait(); ok=0
    if 'keysync' in SETUP:
        py,d=SETUP['keysync']; T=[('HDTF_CONFIRM_'+s,str(W/'inputs'/f'HDTF_CONFIRM_{s}.mp4'),str(W/'inputs'/f'HDTF_CONFIRM_{s}.wav')) for s in CFG['speakers'][:CFG['ks_cap']]]
        save(W/'ks_tasks.json',T); (W/'res/keysync').mkdir(parents=True)
        p=subprocess.Popen([str(py),'-u',str(HERE/'ks_driver.py'),str(d),str(W/'ks_tasks.json'),str(W/'res/keysync'),str(DEADLINE)],stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,errors='replace',env=dict(ENV,CUDA_VISIBLE_DEVICES='1',PYTORCH_CUDA_ALLOC_CONF='expandable_segments:True'))
        threading.Timer(max(1,DEADLINE+60-time.time()),p.kill).start()
        with open(OUT/'log_keysync.txt','w') as f:
            for l in p.stdout:
                f.write(l); f.flush()
                if l.startswith('KSDONE '): x=json.loads(l[7:]); ok+=1; accept('keysync',x['speaker'],x['path'],x['seconds'],dict(gpu=1,peak_gb=x['peak_gb']))
        p.wait(); say('keysync finished, exit',p.returncode,'clips',ok)
        if p.returncode: say(*open(OUT/'log_keysync.txt').read()[-1800:].splitlines()[-10:])
    worker(1,Q)
def pack():
    shutil.copyfile(HERE/'R19A_BUDGET_AMENDMENT.md',OUT/'R19A_BUDGET_AMENDMENT.md')
    save(OUT/'status.json',dict(stage='R19-A',mode=MODE,setup={m:(m in SETUP) for m in READY},valid={m:sum(r['valid'] for r in REC if r['model']==m) for m in READY},total_seconds=time.time()-T0,optimizer_updates=0,protocol_sha256=CFG['protocol_sha256']))
    if REC:
        save(PRIV/'render_manifest.json',REC)
        with zipfile.ZipFile('/kaggle/working/PrivFedTalk_R19A_PRIVATE_MEDIA.zip','w',zipfile.ZIP_STORED) as z:
            for f in sorted(PRIV.rglob('*')):
                if f.is_file(): z.write(f,f.relative_to(PRIV).as_posix())
    shutil.make_archive('/kaggle/working/PrivFedTalk_R19A_'+MODE+'_NUMERIC','zip',OUT); say(open(OUT/'status.json').read())
def main():
    subprocess.run([sys.executable,'-m','pip','install','-q','uv'],check=True)
    if MODE=='GEN':
        g=subprocess.check_output(['nvidia-smi','--query-gpu=name,memory.total','--format=csv,noheader'],text=True).splitlines(); save(OUT/'gpu.json',g); assert len(g)==2 and all('T4' in x for x in g),g
    for a in ('3.8','3.10','3.11'): cmd(['uv','python','install',a],OUT/'setup_python.log')
    prepare(); L=[]
    # Small environments first, so that GPU 0 starts early. LatentSync and KeySync install alongside.
    for m in ('wav2lip','keysync','latentsync15','sadtalker','videoretalking'): t=threading.Thread(target=setup,args=(m,)); t.start(); L.append(t); time.sleep(5)
    if MODE=='PREFLIGHT':
        for t in L: t.join()
        env=dict(ENV,CUDA_VISIBLE_DEVICES=''); sp='HDTF_CONFIRM_'+CFG['speakers'][0]; i=str(W/'inputs'/sp)
        if 'keysync' in SETUP:
            py,d=SETUP['keysync']; save(W/'e.json',[])
            try: cmd([py,'-u',HERE/'ks_driver.py',d,W/'e.json',W,'-1'],OUT/'log_keysync_load.txt',env); say('KEYSYNC networks load OK')
            except Exception as e: say('KEYSYNC load FAILED',*open(OUT/'log_keysync_load.txt').read()[-1500:].splitlines()[-8:])
        if 'wav2lip' in SETUP:
            d=W/'res/wav2lip'/sp; d.mkdir(parents=True); t=time.time()
            try: r_wav2lip(SETUP['wav2lip'],i,d/'out.mp4',OUT/'log_wav2lip_cpu.txt',env); say('WAV2LIP CPU render',probe(d/'out.mp4'),round(time.time()-t))
            except Exception as e: say('WAV2LIP CPU FAILED',repr(e)[:200],*open(OUT/'log_wav2lip_cpu.txt').read()[-900:].splitlines()[-6:])
        if 'latentsync15' in SETUP:
            py,d=SETUP['latentsync15']
            try: cmd([py,'-c','import scripts.inference;import mediapipe,decord,diffusers;print("OK")'],OUT/'log_ls_import.txt',env,d); say('LATENTSYNC import OK')
            except Exception: say('LATENTSYNC import FAILED',*open(OUT/'log_ls_import.txt').read()[-900:].splitlines()[-6:])
            subprocess.run([str(py),'-m','scripts.inference','--help'],cwd=d,env=env,stdout=open(OUT/'ls_help.txt','w'),stderr=subprocess.STDOUT)
        if 'videoretalking' in SETUP:
            d=W/'res/videoretalking'/sp; d.mkdir(parents=True); t=time.time()
            v,a=str(W/'vtest.mp4'),str(W/'vtest.wav'); f=['ffmpeg','-y','-v','error']; cmd(f+['-i',i+'.mp4','-frames:v','25','-c:v','libx264','-qp','0','-pix_fmt','yuv444p',v],W/'m.log'); cmd(f+['-i',i+'.wav','-t','1',a],W/'m.log')
            try: r_videoretalking(SETUP['videoretalking'],str(W/'vtest'),d/'out.mp4',OUT/'log_vrt_cpu.txt',env); say('VIDEORETALKING CPU render',probe(d/'out.mp4'),round(time.time()-t))
            except Exception as e: say('VIDEORETALKING CPU FAILED',repr(e)[:200],*open(OUT/'log_vrt_cpu.txt').read()[-900:].splitlines()[-6:])
        u=shutil.disk_usage('/kaggle/temp'); say('disk free GB',u.free/2**30,'work GB',subprocess.check_output(['du','-s','--block-size=1G',str(W)],text=True).split()[0])
    else:
        Q=queue.Queue(); [Q.put(s) for s in CFG['speakers']]
        A=threading.Thread(target=worker,args=(0,Q)); B=threading.Thread(target=keysync,args=(Q,)); A.start(); B.start(); A.join(); B.join()
    pack()
try: main()
except Exception:
    traceback.print_exc(); pack()
finally: os._exit(0)
