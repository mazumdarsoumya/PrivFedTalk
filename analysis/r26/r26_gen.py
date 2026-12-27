"""R26-GEN: timing-aligned and range-preserving loss arms and adapter-noise renders (seed 42, 8 calibration speakers)."""
import os,sys,json,shutil,tempfile,subprocess,traceback,time,zipfile,importlib.util,hashlib
from pathlib import Path
from uuid import uuid4
sys.dont_write_bytecode=True
P=Path(__file__).resolve().parent
def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda:f.read(1<<20),b''):h.update(b)
    return h.hexdigest()
def save(p,x):Path(p).write_text(json.dumps(x,indent=2,allow_nan=False)+'\n')
def verify(d):
    items={}
    for l in (d/'SHA256_CHECKSUMS.txt').read_text().splitlines():
        h,n=l.split(maxsplit=1);assert sha(d/n)==h,n;items[n]=h
    assert set(items)=={p.relative_to(d).as_posix() for p in d.rglob('*') if p.is_file() and p.name!='SHA256_CHECKSUMS.txt' and '__pycache__' not in p.parts}
    return len(items)
def load(p,n):
    s=importlib.util.spec_from_file_location(n,p);m=importlib.util.module_from_spec(s);s.loader.exec_module(m);return m
def fm(p):
    t=subprocess.check_output(['ffmpeg','-nostdin','-v','error','-i',str(p),'-map','0:v:0','-an','-f','framemd5','-'],text=True,timeout=900)
    return [l.rsplit(',',1)[1].strip() for l in t.splitlines() if l and not l.startswith('#')]
def archive(src,dst,comp=zipfile.ZIP_DEFLATED):
    files=sorted(f for f in src.rglob('*') if f.is_file() and f.name!='SHA256_CHECKSUMS.txt')
    (src/'SHA256_CHECKSUMS.txt').write_text(''.join(f'{sha(f)}  {f.relative_to(src).as_posix()}\n' for f in files))
    with zipfile.ZipFile(dst,'w',comp) as z:
        for f in sorted(src.rglob('*')):
            if f.is_file():z.write(f,f.relative_to(src).as_posix())
    with zipfile.ZipFile(dst) as z:assert z.testzip() is None
    return sha(dst)
def main(input_root,output_root,budget=13500):
    input_root=Path(input_root);output_root=Path(output_root);output_root.mkdir(parents=True,exist_ok=True)
    run=uuid4().hex[:8];name=f'PrivFedTalk_R26_GEN_{run}';out=output_root/name;out.mkdir()
    scratch=Path('/kaggle/temp');scratch.mkdir(parents=True,exist_ok=True);work=Path(tempfile.mkdtemp(prefix=name+'_',dir=scratch));private=work/'private';private.mkdir()
    st=dict(stage='R26-GEN',status='blocked',run_id=run,scored=False,confirmatory=False,scientific_go=False,federation=False,checks={});C=st['checks']
    env=os.environ.copy();env.update(MPLBACKEND='Agg',PYTHONDONTWRITEBYTECODE='1',CUBLAS_WORKSPACE_CONFIG=':4096:8',OMP_NUM_THREADS='4',MKL_NUM_THREADS='4',R14_ABLATION=str(P/'ablation.json'));env.pop('PYTHONHOME',None)
    renders=[];trace=[];effects=[];fails=[]
    try:
        st['package_checksums_verified']=verify(P);p=json.loads((P/'protocol.json').read_text());st['protocol_sha256']=sha(P/'protocol.json')
        for n in ('protocol.json','PROTOCOL.md','ablation.json'):shutil.copyfile(P/n,out/n)
        parent=work/'parent';assert sha(P/'parent_implementation.zip')==p['parent_implementation_sha256'];zipfile.ZipFile(P/'parent_implementation.zip').extractall(parent);verify(parent)
        r=load(parent/'run.py','parent_run');impl=json.loads((parent/'implementation.json').read_text())
        package=work/'design';amend=work/'amendment';r.unpack(parent/'design.zip',package,impl['design_sha256']);r.unpack(parent/'amendment.zip',amend,impl['amendment_sha256']);assert sha(package/'protocol.json')==r.PROTOCOL
        qual=parent/'qualification';proof={(x['speaker'],x['query']):x for x in json.loads((qual/'media_manifest.json').read_text())}
        dev=subprocess.check_output(['nvidia-smi','--query-gpu=name,memory.total','--format=csv,noheader'],text=True).splitlines();assert len(dev)==2 and all('T4' in x for x in dev),dev;save(out/'gpu_inventory.json',dev)
        roots=sorted({x.parent for x in input_root.rglob('source_manifest.csv') if (x.parent/'raw_av/full').is_dir()});assert len(roots)==1,'attach HDTF';root=roots[0]
        tasks=json.loads((package/'tasks.json').read_text())
        for t in tasks:assert sha(root/t['path'])==t['sha256'],t['path']
        q=r.load(package/'source/qualify_cpu.py','qualification_media');r.load(amend/'media_extract_v13.py','v13').install(q,amend)
        r.prepare_train(q,root,work,out,package,proof)
        got={x['speaker']:x for x in json.loads((out/'training_media_manifest.json').read_text())}
        C['support_reference_and_audio_identical_to_r713']=all(got[s][k]==v[k] for s,v in p['r713_training_media'].items() for k in ('reference_sha256','support_audio_sha256'))
        C['support_decoded_frames_identical']=all(hashlib.sha256(''.join(fm(work/'training_media'/s/'support.mkv')).encode()).hexdigest()==h for s,h in p['support_decoded_frames_sha256'].items())
        assert C['support_reference_and_audio_identical_to_r713'] and C['support_decoded_frames_identical']
        print('Training media verified for 8 speakers.',flush=True)
        py,repo,uv=r.setup(work,out,package,env,True);print('MuseTalk environment ready.',flush=True)
        speakers=[f'HDTF_CAL_{i:03d}' for i in range(1,9)];procs=[];start=time.monotonic()
        for i in range(2):
            dest=out/f'gpu{i}';dest.mkdir();log=(dest/'worker.log').open('w');e=env.copy();e['CUDA_VISIBLE_DEVICES']=str(i)
            procs.append((subprocess.Popen([str(py),str(P/'r26_worker.py'),str(package),str(work),str(dest),str(private),json.dumps(speakers[i::2]),str(budget)],env=e,cwd=repo,stdout=log,stderr=subprocess.STDOUT),log,dest))
        try:
            while any(pr.poll() is None for pr,_,_ in procs):
                if time.monotonic()-start>budget+300:break
                time.sleep(60);print('workers',[(pr.poll(),len(json.loads((d/'renders.json').read_text())) if (d/'renders.json').is_file() else 0) for pr,_,d in procs],flush=True)
        finally:
            for pr,log,_ in procs:
                if pr.poll() is None:pr.terminate();pr.wait(timeout=60)
                log.close()
        col=lambda n:[x for _,_,d in procs if (d/n).is_file() for x in json.loads((d/n).read_text())]
        save(out/'resource_use.json',col('resource_use.json'));lags=col('residual_lags.json');save(out/'residual_lags.json',lags);trace,effects,renders,fails=col('train_trace.json'),col('adapter_effects.json'),col('renders.json'),col('failures.json')
        save(out/'train_trace.json',trace);save(out/'adapter_effects.json',effects);save(out/'render_manifest.json',renders);save(out/'worker_failures.json',fails)
        assert all(sha(private/x['relative_path'])==x['sha256'] for x in renders)
        # Replay: the reference arm must decode to the same frames as R7.13 lora42 (deterministic FP32 pipeline).
        cands=[x for x in input_root.rglob('*.bin') if sha(x)==p['r713_private_sha256']];C['r713_archive_found']=len(cands)==1;rep=[]
        if cands:
            with zipfile.ZipFile(cands[0]) as z:
                for x in [x for x in renders if x['arm']=='ref']:
                    o=[m for m in p['r713_lora42_renders'] if m['speaker']==x['speaker'] and m['query']==x['query']][0];tmp=work/'r713.mkv';tmp.write_bytes(z.read(o['relative_path']))
                    rep.append(dict(speaker=x['speaker'],query=x['query'],identical=fm(tmp)==fm(private/x['relative_path'])));tmp.unlink()
        save(out/'reference_replay.json',rep);C['reference_replays_r713']=bool(rep) and all(x['identical'] for x in rep);C['reference_replays_checked']=len(rep)
        labels=[v for run in json.load(open(P/'ablation.json'))['runs'] for v in run['snapshots'].values()];cfg=json.load(open(P/'ablation.json'))
        exp={(s,qq,a) for s in speakers for qq in ('query1','query2') for a in labels}|{(s,qq,x['label']) for s in speakers for qq in cfg['dp_queries'] for x in cfg['dp']};act={(x['speaker'],x['query'],x['arm']) for x in renders}
        st.update(renders=len(renders),expected_renders=len(exp),optimizer_updates=len(trace),worker_failures=len(fails),missing=sorted(map(list,exp-act)))
        st['status']='generation_complete' if act==exp and not fails else 'generation_partial'
    except Exception as e:
        st.update(error=repr(e),traceback=traceback.format_exc());print(st['traceback'],flush=True)
    finally:
        if renders:
            save(private/'render_manifest.json',renders);save(private/'adapter_effects.json',effects)
            pp=output_root/(name+'_PRIVATE_MEDIA.bin');st['private_archive_sha256']=archive(private,pp,zipfile.ZIP_STORED);st['private_archive_name']=pp.name
        save(out/'status.json',st);zp=output_root/(name+('_FINAL.zip' if st['status']=='generation_complete' else '_BLOCKED.zip' if st['status']=='blocked' else '_PROGRESS.zip'))
        print(json.dumps({k:v for k,v in st.items() if k!='traceback'},indent=2),flush=True);print('Verified metadata archive:',zp,'SHA-256:',archive(out,zp),flush=True)
