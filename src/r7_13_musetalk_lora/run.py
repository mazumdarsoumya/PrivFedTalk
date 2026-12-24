"""R7.13 locked execution orchestrator. Separate private media and numerical evidence."""
import sys,os,json,csv,zipfile,hashlib,subprocess,shutil,tempfile,traceback,importlib.util,time,wave
from pathlib import Path
from uuid import uuid4
from decimal import Decimal
sys.dont_write_bytecode=True
P=Path(__file__).resolve().parent
PROTOCOL='9a5f6b5a9b544ffdf0324d01a5ec3d3b5d59dde71c98dd491dce949cf289f029'
Q_SHA='66f8e92465bf1c0baabc63cc83147eb7ab548a1b3ef19b9796c9a4486212ed84'

def sha(p):
 h=hashlib.sha256()
 with Path(p).open('rb') as f:
  for b in iter(lambda:f.read(1<<20),b''):h.update(b)
 return h.hexdigest()
def save(p,x):Path(p).write_text(json.dumps(x,indent=2,allow_nan=False)+'\n')
def verify(d):
 listed={}
 for l in (d/'SHA256_CHECKSUMS.txt').read_text().splitlines():
  h,n=l.split(maxsplit=1);assert n not in listed and sha(d/n)==h,n;listed[n]=h
 assert set(listed)=={p.relative_to(d).as_posix() for p in d.rglob('*') if p.is_file() and p!=d/'SHA256_CHECKSUMS.txt'},'Manifest inventory mismatch'
 return len(listed)
def unpack(zp,d,expected=None):
 if expected:assert sha(zp)==expected,zp
 with zipfile.ZipFile(zp) as z:
  assert z.testzip() is None
  for n in z.namelist():assert not n.startswith('/') and '..' not in Path(n).parts
  z.extractall(d)
 return verify(d)
def archive(d,p,compression=zipfile.ZIP_DEFLATED):
 files=sorted(f for f in d.rglob('*') if f.is_file() and f!=d/'SHA256_CHECKSUMS.txt');(d/'SHA256_CHECKSUMS.txt').write_text(''.join(f'{sha(f)}  {f.relative_to(d).as_posix()}\n' for f in files))
 with zipfile.ZipFile(p,'w',compression,allowZip64=True) as z:
  for f in sorted(d.rglob('*')):
   if f.is_file():z.write(f,f.relative_to(d).as_posix())
 with zipfile.ZipFile(p) as z:
  assert z.testzip() is None
  for l in z.read('SHA256_CHECKSUMS.txt').decode().splitlines():
   h,n=l.split(maxsplit=1);digest=hashlib.sha256()
   with z.open(n) as f:
    for b in iter(lambda:f.read(1<<20),b''):digest.update(b)
   assert digest.hexdigest()==h,n
 return sha(p)
def cmd(args,log,env=None,cwd=None,timeout=1800):
 with Path(log).open('a') as f:
  f.write('\nCOMMAND: '+repr(list(map(str,args)))+'\n');f.flush()
  try:subprocess.run(list(map(str,args)),stdout=f,stderr=subprocess.STDOUT,check=True,env=env,cwd=cwd,timeout=timeout)
  except Exception:print(Path(log).read_text(errors='replace')[-4000:],flush=True);raise

def load(path,name):
 s=importlib.util.spec_from_file_location(name,path);m=importlib.util.module_from_spec(s);s.loader.exec_module(m);return m

def setup(work,out,package,env,full):
 log=out/'setup.log';cmd([sys.executable,'-m','pip','install','uv'],log,env=env);uv=shutil.which('uv');assert uv
 cmd([uv,'python','install','3.10.22'],log,env=env);venv=work/'py310';cmd([uv,'venv','--python','3.10.22',venv],log,env=env);py=venv/'bin/python';pip=[uv,'pip','install','--python',py]
 cmd(pip+['torch==2.0.1+cu118','torchvision==0.15.2+cu118','torchaudio==2.0.2+cu118','--index-url','https://download.pytorch.org/whl/cu118'],log,env=env)
 cmd(pip+['numpy==1.23.5','setuptools==80.10.2','wheel==0.48.0','pip==26.3','packaging==26.4','scipy==1.11.4','six==1.17.0'],log,env=env)
 cmd(pip+['--no-build-isolation','--no-deps','chumpy==0.70'],log,env=env)
 skip={'torch','torchvision','torchaudio','triton','mmcv','chumpy'};req=[r for r in (P/'historical_freeze.txt').read_text().splitlines() if '==' in r and r.split('==')[0].lower() not in skip];req += ['scikit-image==0.22.0','imageio==2.38.0','tifffile==2025.5.10'];(work/'requirements.txt').write_text('\n'.join(req)+'\n')
 cmd(pip+['--no-deps','-r',work/'requirements.txt'],log,env=env)
 cmd(pip+['--no-deps','--only-binary',':all:','mmcv==2.0.1','-f','https://download.openmmlab.com/mmcv/dist/cu118/torch2.0.0/index.html'],log,env=env)
 repo=work/'MuseTalk';repo.mkdir();commit=json.loads((package/'protocol.json').read_text())['backbone_commit'];cmd(['git','init',repo],log);cmd(['git','-C',repo,'fetch','--depth','1','https://github.com/TMElyralab/MuseTalk.git',commit],log);cmd(['git','-C',repo,'checkout','--detach','FETCH_HEAD'],log);assert subprocess.check_output(['git','-C',repo,'rev-parse','HEAD'],text=True).strip()==commit
 env['PYTHONPATH']=str(repo)+os.pathsep+env.get('PYTHONPATH','')
 # Check the actual pinned stack before model loading.
 smoke="import torch,cv2,numpy,matplotlib;from mmpose.apis import init_model;from mmcv.ops import nms;assert torch.__version__=='2.0.1+cu118';assert matplotlib.get_backend().lower()=='agg';print(torch.__version__,torch.cuda.device_count(),cv2.__version__,numpy.__version__);assert numpy.__version__=='1.23.5';assert cv2.__version__=='4.9.0'"
 cmd([py,'-c',smoke],out/'environment_preflight.log',env=env,cwd=repo)
 if full:
  cmd([py,package/'historical_r7/source/fetch_weights_original.py'],out/'weights.log',env=env,cwd=repo,timeout=3600)
  expected=json.loads((package/'historical_r7/model_hashes.json').read_text())['hashes'];assert {str(p.relative_to(repo/'models')):sha(p) for p in (repo/'models').rglob('*') if p.is_file()}==expected
 else:
  script="from huggingface_hub import hf_hub_download;import shutil,sys;shutil.copyfile(hf_hub_download('yzd-v/DWPose','dw-ll_ucoco_384.pth',revision='1a7144101628d69ee7a3768d1ee3a094070dc388'),sys.argv[1])";dest=repo/'models/dwpose/dw-ll_ucoco_384.pth';dest.parent.mkdir(parents=True);cmd([py,'-c',script,dest],out/'weights.log',env=env,cwd=repo);assert sha(dest)==json.loads((package/'historical_r7/model_hashes.json').read_text())['hashes']['dwpose/dw-ll_ucoco_384.pth']
 cmd([uv,'pip','freeze','--python',py],out/'pip_freeze.txt',env=env)
 return py,repo,uv

def prepare_train(q,root,work,out,package,proof):
 rows=list(csv.DictReader((package/'approved_calibration_cohort.csv').open()));tasks=json.loads((package/'tasks.json').read_text());records=[]
 for r in rows:
  sp=r['speaker_pseudonym'];d=work/'training_media'/sp;d.mkdir(parents=True);src=root/r['media_path'];log=out/'media_preparation.log';refstart=float(r['reference_start']);support=float(r['support_start']);q.extract_video(src,refstart,d/'enroll.mkv',log,2);q.cmd(['ffmpeg','-nostdin','-y','-v','error','-i',d/'enroll.mkv','-vf','select=eq(n\\,25)','-frames:v','1',d/'ref.png'],log)
  q.extract_video(src,support,d/'support.mkv',log,60)
  # Extend v1.3's sample-count audio extraction to the already locked 60s support. Same zero-origin and resampling contract; no padding.
  a=int(Decimal(str(support))*16000);n=960000;af=f'aresample=16000:async=0,atrim=start_sample={a}:end_sample={a+n},asetpts=N/SR/TB'
  q.cmd(['ffmpeg','-nostdin','-y','-v','error','-copyts','-i',src,'-map','0:a:0','-vn','-af',af,'-ac','1','-ar','16000','-c:a','pcm_s16le',d/'support.wav'],log,timeout=900)
  with wave.open(str(d/'support.wav')) as w:assert (w.getnchannels(),w.getsampwidth(),w.getframerate(),w.getnframes())==(1,2,16000,n)
  for t in (t for t in tasks if t['speaker']==sp):
   name=t['query'];q.extract_audio(root/t['path'],t['start'],d/(name+'.wav'),log);old=proof[(sp,name)]['media_hashes'];assert sha(d/(name+'.wav'))==old['aligned.wav'] and sha(d/'ref.png')==old['ref.png'],('qualified reference/audio bytes differ',sp,name)
  records.append(dict(speaker=sp,reference_sha256=sha(d/'ref.png'),support_video_sha256=sha(d/'support.mkv'),support_audio_sha256=sha(d/'support.wav'),support_frames=1500,support_audio_samples=n,query_names=[t['query'] for t in tasks if t['speaker']==sp]));save(out/'training_media_manifest.json',records);print('Training media prepared',sp,flush=True)
 assert len(records)==8

def main(mode,input_root,output_root,dataset_root='',private_path='',budget=36000):
 input_root=Path(input_root);output_root=Path(output_root);output_root.mkdir(parents=True,exist_ok=True);run=uuid4().hex[:8];base=f'PrivFedTalk_R7_13_{mode}_{run}';out=output_root/base;out.mkdir();scratch=Path('/kaggle/temp');scratch.mkdir(exist_ok=True);work=Path(tempfile.mkdtemp(prefix=base+'_',dir=scratch));status=dict(stage='R7.13-'+mode,status='blocked',protocol_sha256=PROTOCOL,implementation_package_verified=False,qualification_verified=False,source_hashes_verified=0,optimizer_updates=0,generator_authorized=False,generator_executed=False,confirmatory=False,scientific_go=False,federation=False)
 private=work/'private';private.mkdir();env=os.environ.copy();env.update(MPLBACKEND='Agg',PYTHONDONTWRITEBYTECODE='1',CUBLAS_WORKSPACE_CONFIG=':4096:8',OMP_NUM_THREADS='4',MKL_NUM_THREADS='4');env.pop('PYTHONHOME',None)
 try:
  status['implementation_package_checksums']=verify(P);status['implementation_package_verified']=True;impl=json.loads((P/'implementation.json').read_text());status['implementation_sha256']=sha(P/'implementation.json');assert impl['protocol_sha256']==PROTOCOL;assert all(sha(P/n)==h for n,h in impl['code_sha256'].items())
  package=work/'design';amend=work/'amendment';unpack(P/'design.zip',package,impl['design_sha256']);unpack(P/'amendment.zip',amend,impl['amendment_sha256']);assert sha(package/'protocol.json')==PROTOCOL
  qual=P/'qualification';orig={n:h for h,n in (l.split(maxsplit=1) for l in (qual/'original_manifest.txt').read_text().splitlines())};assert all(sha(f)==orig[f.name] for f in qual.iterdir() if f.name!='original_manifest.txt');qs=json.loads((qual/'status.json').read_text());assert qs['protocol_sha256']==PROTOCOL and qs['status']=='qualification_complete' and qs['qualified_primary_speakers']==8 and qs['real_queries_scored']==20 and qs['media_failures']==0 and qs['failed_tracks']==0;status['qualification_verified']=True
  for n in ('protocol.json','PROTOCOL.md','Research_Tracker_A-F.md'):shutil.copyfile(package/n,out/n)
  for n in ('implementation.json','IMPLEMENTATION.md'):shutil.copyfile(P/n,out/n)
  roots=[Path(dataset_root)] if dataset_root else sorted({p.parent for p in input_root.rglob('source_manifest.csv') if (p.parent/'raw_av/full').is_dir()});assert len(roots)==1,'Attach original HDTF dataset';root=roots[0];tasks=json.loads((package/'tasks.json').read_text());checks={t['path']:t['sha256'] for t in tasks};assert len(checks)==12
  for n,h in checks.items():assert sha(root/n)==h,n
  status['source_hashes_verified']=12;proof={(r['speaker'],r['query']):r for r in json.loads((qual/'media_manifest.json').read_text())};assert len(proof)==20
  q=load(package/'source/qualify_cpu.py','qualification_media');load(amend/'media_extract_v13.py','v13').install(q,amend)
  if mode=='GEN':
   devices=subprocess.check_output(['nvidia-smi','--query-gpu=name,memory.total','--format=csv,noheader'],text=True).splitlines();assert len(devices)==2 and all('T4' in s for s in devices),devices;save(out/'gpu_inventory.json',devices)
   prepare_train(q,root,work,out,package,proof);status['training_media_ready']=True
   py,repo,uv=setup(work,out,package,env,True);status['runtime_preflight_passed']=True;status['generator_authorized']=True
   procs=[];start=time.monotonic();speakers=[f'HDTF_CAL_{i:03d}' for i in range(1,9)]
   for i in range(2):
    dest=out/f'gpu{i}';dest.mkdir();log=(dest/'worker.log').open('w');e=env.copy();e['CUDA_VISIBLE_DEVICES']=str(i)
    proc=subprocess.Popen([str(py),str(P/'worker.py'),str(package),str(work),str(dest),str(private),json.dumps(speakers[i::2]),str(budget)],env=e,cwd=repo,stdout=log,stderr=subprocess.STDOUT);procs.append((proc,log,dest))
   status['generator_worker_launched']=True
   try:
    while any(p.poll() is None for p,_,_ in procs):
     if time.monotonic()-start>budget+120:break
     time.sleep(15)
     print('GPU workers:',[(p.poll(),(d/'train_trace.json').stat().st_size if (d/'train_trace.json').is_file() else 0) for p,_,d in procs],flush=True)
   finally:
    for proc,log,dest in procs:
     if proc.poll() is None:proc.terminate();proc.wait(timeout=60)
     log.close()
   def collect(name):return [r for _,_,d in procs if (d/name).is_file() for r in json.loads((d/name).read_text())]
   trace=collect('train_trace.json');effects=collect('adapter_effects.json');renders=collect('renders.json');fails=collect('failures.json');status.update(generator_executed=bool(trace or renders),optimizer_updates=len(trace),adapters=len(effects),renders=len(renders),worker_failures=len(fails),worker_exit_codes=[p.returncode for p,_,_ in procs]);save(out/'train_trace.json',trace);save(out/'adapter_effects.json',effects);save(out/'render_manifest.json',renders);save(out/'worker_failures.json',fails)
   expected={(t['speaker'],t['query'],a) for t in tasks for a in ['frozen','lora42','lora123','lora2026']};actual={(r['speaker'],r['query'],r['arm']) for r in renders};assert len(actual)==len(renders);assert all(sha(private/r['relative_path'])==r['sha256'] for r in renders);assert len({(r['speaker'],r['seed'],r['step']) for r in trace})==len(trace)
   geo=[]
   for _,_,d in procs:
    for f in d.glob('*_reference_geometry.json'):geo.append(dict(speaker=f.name.split('_reference_geometry')[0],**json.loads(f.read_text())))
   save(private/'reference_geometry.json',geo);save(private/'render_manifest.json',renders);
   status['status']='generation_complete' if len(trace)==6144 and len(effects)==24 and actual==expected and not fails and all(p.returncode==0 for p,_,_ in procs) and {(r['speaker'],r['seed'],r['step']) for r in trace}=={(sp,seed,step) for sp in speakers for seed in (42,123,2026) for step in range(1,257)} and {(r['speaker'],r['seed']) for r in effects}=={(sp,seed) for sp in speakers for seed in (42,123,2026)} else 'generation_partial'
   save(private/'provenance.json',dict(protocol_sha256=PROTOCOL,implementation_sha256=status['implementation_sha256'],run_id=run,status=status['status'],optimizer_updates=len(trace),adapters=len(effects)))
   # Generated videos and checkpoints are private. Do not attach this archive to chat.
   for f in private.rglob('*.partial.mkv'):f.unlink()
   pp=output_root/(base+'_PRIVATE_MEDIA.zip');status['private_archive_sha256']=archive(private,pp,zipfile.ZIP_STORED);status['private_archive_name']=pp.name
  elif mode=='SCORE':
   env['CUDA_VISIBLE_DEVICES']='';paths=[Path(private_path)] if private_path else list(input_root.rglob('PrivFedTalk_R7_13_GEN_*_PRIVATE_MEDIA.zip'))+list(input_root.rglob('PrivFedTalk_R7_13_GEN_*_PRIVATE_MEDIA.bin'));assert len(paths)==1,'Attach one private generation archive';meta=list(input_root.rglob('PrivFedTalk_R7_13_GEN_*_FINAL.zip'))+list(input_root.rglob('PrivFedTalk_R7_13_GEN_*_FINAL.bin'));assert len(meta)==1,'Attach the corresponding numerical GEN FINAL ZIP as well';genmeta=work/'gen_metadata';unpack(meta[0],genmeta);gs=json.loads((genmeta/'status.json').read_text());assert gs['status']=='generation_complete' and gs['protocol_sha256']==PROTOCOL and gs['implementation_sha256']==status['implementation_sha256'];unpack(paths[0],private,gs['private_archive_sha256']);prov=json.loads((private/'provenance.json').read_text());assert prov['protocol_sha256']==PROTOCOL and prov['implementation_sha256']==status['implementation_sha256'] and prov['status']=='generation_complete' and prov['optimizer_updates']==6144 and prov['adapters']==24;renders=json.loads((private/'render_manifest.json').read_text());assert len(renders)==80 and len({(r['speaker'],r['query'],r['arm']) for r in renders})==80
   for r in renders:assert sha(private/r['relative_path'])==r['sha256']
   for t in tasks:
    r=q.prepare_task(t,root,work,out);old=proof[(t['speaker'],t['query'])]['media_hashes'];assert all(r['media_hashes'][n]==old[n] for n in ('ref.png','aligned.wav','source_minus8.wav','source_plus8.wav'));d=work/'av_clips'/t['speaker']/t['query'];
    for a in ['frozen','lora42','lora123','lora2026']:os.symlink(private/'renders'/t['speaker']/t['query']/(a+'.mkv'),d/(a+'.mkv'))
   py,repo,uv=setup(work,out,package,env,False)
   for k,rel in [('yunet','face_detection_yunet/face_detection_yunet_2023mar.onnx'),('sface','face_recognition_sface/face_recognition_sface_2021dec.onnx')]:
    cmd(['curl','--fail','--location','--retry','2','--output',work/(k+'.onnx'),'https://huggingface.co/opencv/opencv_zoo/resolve/main/models/'+rel],out/'weights.log');assert sha(work/(k+'.onnx'))==json.loads((package/'protocol.json').read_text())['secondary']['sface_weights'][k]
   cmd([py,P/'score_geometry.py',package,work,out,repo,private],out/'geometry.log',env=env,cwd=repo,timeout=budget)
   # Use the exact qualified SyncNet runner and exact patched pipeline, on CPU, with generated arms only.
   sync=work/'syncnet';sync.mkdir();commit=json.loads((package/'protocol.json').read_text())['sync']['commit'];cmd(['git','init',sync],out/'sync_setup.log');cmd(['git','-C',sync,'fetch','--depth','1','https://github.com/joonson/syncnet_python.git',commit],out/'sync_setup.log');cmd(['git','-C',sync,'checkout','--detach','FETCH_HEAD'],out/'sync_setup.log');assert subprocess.check_output(['git','-C',sync,'rev-parse','HEAD'],text=True).strip()==commit
   qp=json.loads((qual/'evaluator_provenance.json').read_text());assert sha(sync/'run_pipeline.py')==qp['original_pipeline_sha256'];shutil.copyfile(qual/'r781_pipeline.py',sync/'r781_pipeline.py');assert sha(sync/'r781_pipeline.py')==qp['patched_pipeline_sha256']
   for rel,h in qp['weights'].items():
    dest=sync/rel;dest.parent.mkdir(parents=True,exist_ok=True);cmd(['curl','--fail','--location','--retry','2','--output',dest,'https://www.robots.ox.ac.uk/~vgg/software/lipsync/data/'+Path(rel).name],out/'sync_setup.log');assert sha(dest)==h
   # Separate CPU evaluator environment retains the exact qualified dependency versions.
   sv=work/'sync_cpu';cmd([uv,'venv','--python','3.10.22',sv],out/'sync_setup.log',env=env);spy=sv/'bin/python';pip=[uv,'pip','install','--python',spy];cmd(pip+['torch==2.0.1+cpu','torchvision==0.15.2+cpu','--index-url','https://download.pytorch.org/whl/cpu'],out/'sync_setup.log',env=env);cmd(pip+['numpy==1.23.5','scipy==1.11.4','opencv-python-headless==4.9.0.80','python_speech_features==0.6','scenedetect==0.6.7','tqdm==4.67.1','setuptools==80.10.2','wheel'],out/'sync_setup.log',env=env)
   save(work/'tasks.json',[dict(speaker=t['speaker'],query=t['query'],arms=['frozen','lora42','lora123','lora2026']) for t in tasks]);sd=out/'sync';sd.mkdir();shutil.copyfile(package/'source/sync_runner.py',sync/'r713_sync_runner.py');cmd([spy,sync/'r713_sync_runner.py',work,sd,sync,'15'],out/'sync_execution.log',env=env,cwd=sync,timeout=budget);cmd([spy,P/'merge_scores.py',package,out,qual],out/'merge.log',env=env);metrics=json.loads((out/'query_metrics.json').read_text());an=json.loads((out/'analysis.json').read_text());assert len(metrics)==80;status.update(status='scoring_complete',score_rows=len(metrics),sync_failures=len(json.loads((sd/'failures.json').read_text())),primary_complete=an['primary'] is not None,sync_guardrail=an['sync_guardrail'],sface_guardrail=an['sface_guardrail'],generator_executed=False)
  else:raise ValueError(mode)
 except Exception as e:status.update(error=repr(e),traceback=traceback.format_exc());print(status['traceback'],flush=True)
 finally:
  save(out/'status.json',status);suffix='FINAL' if status['status'] in ('generation_complete','scoring_complete') else 'BLOCKED' if status['status']=='blocked' else 'PROGRESS';zp=output_root/(base+'_'+suffix+'.zip');h=archive(out,zp);print(json.dumps(status,indent=2));print('Verified metadata archive:',zp,'SHA-256:',h,flush=True)
  # On failure, retain scratch/private media for manual recovery in the session; do not silently discard.
  if status['status'] in ('generation_complete','scoring_complete'):shutil.rmtree(work,ignore_errors=True)
  else:print('Private scratch retained:',work,flush=True)
if __name__=='__main__':main(*sys.argv[1:6],budget=int(sys.argv[6]))
