"""R26 scoring shard: unchanged R8-B-SCORE evaluator (197-frame window) on R26 renders, plus the R20-A lip-aperture series."""
import sys,os,json,shutil,tempfile,traceback,subprocess,hashlib,zipfile,importlib.util,wave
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
        h,n=l.split(maxsplit=1);assert n not in items and not Path(n).is_absolute() and '..' not in Path(n).parts and sha(d/n)==h,n;items[n]=h
    assert set(items)=={p.relative_to(d).as_posix() for p in d.rglob('*') if p.is_file() and p!=d/'SHA256_CHECKSUMS.txt' and '__pycache__' not in p.relative_to(d).parts}
    return len(items)
def unpack(p,d,expected,check=True):
    assert sha(p)==expected,('archive SHA256 mismatch',str(p))
    with zipfile.ZipFile(p) as z:
        assert len(set(z.namelist()))==len(z.namelist()) and z.testzip() is None
        for n in z.namelist():assert not Path(n).is_absolute() and '..' not in Path(n).parts
        z.extractall(d)
    return verify(d) if check else len(list(d.rglob('*')))
def substitute(path,pairs):
    text=path.read_text()
    for old,new in pairs:
        c=text.count(old);assert c==1,('substitution count',path.name,old,c);text=text.replace(old,new)
    path.write_text(text);return sha(path)
def frame_hashes(p):
    text=subprocess.check_output(['ffmpeg','-nostdin','-v','error','-i',str(p),'-map','0:v:0','-an','-f','framemd5','-'],text=True,timeout=300)
    return [l.rsplit(',',1)[1].strip() for l in text.splitlines() if l and not l.startswith('#')]
def trim_video(src,dst,n,log):
    """First n decoded frames, bit-identical: stream copy, else lossless FFV1 of the decoded frames."""
    full=frame_hashes(src);assert len(full)>=n,(str(src),len(full))
    subprocess.run(['ffmpeg','-nostdin','-y','-v','error','-i',str(src),'-map','0:v:0','-frames:v',str(n),'-c:v','copy','-an',str(dst)],check=True,stderr=open(log,'a'))
    method='stream_copy'
    if frame_hashes(dst)!=full[:n]:
        dst.unlink();method='ffv1_lossless'
        subprocess.run(['ffmpeg','-nostdin','-y','-v','error','-i',str(src),'-map','0:v:0','-frames:v',str(n),'-c:v','ffv1','-level','3','-an',str(dst)],check=True,stderr=open(log,'a'))
    assert frame_hashes(dst)==full[:n],('decoded frames differ after trim',str(src))
    return dict(native_frames=len(full),method=method)
def trim_wav(p,samples):
    with wave.open(str(p),'rb') as w:
        par=w.getparams();assert (par.nchannels,par.sampwidth,par.framerate)==(1,2,16000) and par.nframes>=samples;data=w.readframes(samples)
    tmp=p.with_suffix('.tmp.wav')
    with wave.open(str(tmp),'wb') as w:w.setnchannels(1);w.setsampwidth(2);w.setframerate(16000);w.writeframes(data)
    tmp.replace(p)

def main(input_root,output_root,shard):
    input_root=Path(input_root);output_root=Path(output_root);output_root.mkdir(parents=True,exist_ok=True)
    protocol=json.loads((P/'protocol.json').read_text());ARMS=protocol['shards'][str(shard)]
    base=f'PrivFedTalk_R26_SCORE_shard{shard}_'+uuid4().hex[:8];out=output_root/base;out.mkdir()
    scratch=Path('/kaggle/temp');scratch.mkdir(exist_ok=True);work=Path(tempfile.mkdtemp(prefix=base+'_',dir=scratch))
    status=dict(stage='R26-SCORE',status='blocked',shard=shard,arms=ARMS,optimizer_updates=0,generator_executed=False,scientific_go=False,confirmatory=False,federation=False)
    try:
        status['package_checksums_verified']=verify(P);status['scoring_protocol_sha256']=sha(P/'protocol.json');N=protocol['window_frames']
        for n in ('protocol.json','PROTOCOL.md'):shutil.copyfile(P/n,out/n)
        parent=work/'parent';status['parent_implementation_checksums']=unpack(P/'parent_implementation.zip',parent,protocol['parent_implementation_sha256'])
        spec=importlib.util.spec_from_file_location('parent_run',parent/'run.py');r=importlib.util.module_from_spec(spec);spec.loader.exec_module(r)
        impl=json.loads((parent/'implementation.json').read_text());assert all(sha(parent/n)==h for n,h in impl['code_sha256'].items())
        package=work/'design';amend=work/'amendment';unpack(parent/'design.zip',package,impl['design_sha256']);unpack(parent/'amendment.zip',amend,impl['amendment_sha256']);assert sha(package/'protocol.json')==r.PROTOCOL
        qual=parent/'qualification';qs=json.loads((qual/'status.json').read_text());assert qs['status']=='qualification_complete'
        proof={(x['speaker'],x['query']):x['media_hashes'] for x in json.loads((qual/'media_manifest.json').read_text())}
        gmeta=work/'r26meta';zs=[p for p in sorted(input_root.rglob('PrivFedTalk_R26_GEN_*.zip'))];ds=[p.parent for p in sorted(input_root.rglob('status.json')) if json.loads(p.read_text()).get('stage')=='R26-GEN']
        assert len(zs)+len(ds)>=1,'attach the output of the R26 generation notebook'
        if zs:status['r26_numeric_sha256']=sha(zs[0]);unpack(zs[0],gmeta,status['r26_numeric_sha256'],check=False)
        else:shutil.copytree(ds[0],gmeta)
        g=json.loads((gmeta/'status.json').read_text());assert g['stage']=='R26-GEN' and g['status'] in ('generation_complete','generation_partial');status['r26_generation_status']=g['status'];R26=g['private_archive_sha256']
        def locate(expected):
            m=[p for p in sorted(input_root.rglob('*.bin')) if sha(p)==expected]
            assert len(m)==1,('attach exactly one archive with sha256',expected,[str(x) for x in m]);return m[0]
        evidence=json.loads((P/'parent_evidence.json').read_text());media={}
        for key,h in (('parent',protocol['parent_private_sha256']),('r14',R26)):
            d=work/(key+'_media');status[key+'_media_files']=unpack(locate(h),d,h,check=False);media[key]=d
        pman={(x['speaker'],x['query'],x['arm']):x for x in json.loads((media['parent']/'render_manifest.json').read_text())}
        for x in evidence['renders']:assert pman[(x['speaker'],x['query'],x['arm'])]==x and sha(media['parent']/x['relative_path'])==x['sha256']
        man={(x['speaker'],x['query'],x['arm']):x for x in json.loads((gmeta/'render_manifest.json').read_text())}
        assert json.loads((media['r14']/'render_manifest.json').read_text())==json.loads((gmeta/'render_manifest.json').read_text())
        geo=json.loads((media['parent']/'reference_geometry.json').read_text());assert {x['speaker']:x for x in geo}=={x['speaker']:x for x in evidence['reference_geometry']}
        roots=sorted({p.parent for p in input_root.rglob('source_manifest.csv') if (p.parent/'raw_av/full').is_dir()});assert len(roots)==1,'Attach original HDTF dataset'
        root=roots[0];alltasks=json.loads((package/'tasks.json').read_text());checks={t['path']:t['sha256'] for t in alltasks};assert len(checks)==12
        for n,h in checks.items():assert sha(root/n)==h,n
        tasks=[t for t in alltasks if t['query'] in protocol['shard_queries'][str(shard)]];assert len(tasks)==8*len(protocol['shard_queries'][str(shard)])
        for t in tasks:
            for a in ARMS:x=man[(t['speaker'],t['query'],a)];assert sha(media['r14']/x['relative_path'])==x['sha256'] and x['frames']==200
        status['archive_inputs_verified']=True;status['source_hashes_verified']=12;print('R7.13 and R14 archive hashes verified.',flush=True)
        pkgN=work/'design_n';shutil.copytree(package,pkgN);status['patched_sha256']={}
        for rel,pairs in protocol['substitutions'].items():status['patched_sha256'][rel]=substitute(pkgN/rel,[tuple(x) for x in pairs])
        assert status['patched_sha256']==protocol['r8b_patched_sha256_source'],'evaluator source differs from R8-B-SCORE'
        (pkgN/'tasks.json').write_text(json.dumps(tasks,indent=2)+'\n')
        geomN=work/'score_geometry_n.py';shutil.copyfile(P/'score_geometry_r8.py',geomN)
        gsubs=[tuple(x) for x in protocol['geometry_substitutions']];gsubs[0]=(gsubs[0][0],gsubs[0][1].replace("'__ARMS__'",repr(ARMS)[1:-1]))
        status['patched_sha256']['score_geometry_r8.py']=substitute(geomN,gsubs)
        q=r.load(package/'source/qualify_cpu.py','qualification_media');r.load(amend/'media_extract_v13.py','v13').install(q,amend)
        private=work/'scoring_media';private.mkdir();save(private/'reference_geometry.json',geo)
        env=os.environ.copy();env.update(CUDA_VISIBLE_DEVICES='',MPLBACKEND='Agg',PYTHONDONTWRITEBYTECODE='1',OMP_NUM_THREADS='4',MKL_NUM_THREADS='4');env.pop('PYTHONHOME',None)
        prep=[];log=out/'media_preparation.log'
        for t in tasks:
            s,k=t['speaker'],t['query'];x=q.prepare_task(t,root,work,out);assert all(x['media_hashes'][n]==proof[(s,k)][n] for n in ('ref.png','aligned.wav','source_minus8.wav','source_plus8.wav'))
            d=work/'av_clips'/s/k;dest=private/'renders'/s/k;dest.mkdir(parents=True);row=dict(speaker=s,query=k,window_frames=N)
            src=d/'real_control.mkv';full=d/'real_control_full.mkv';src.rename(full);row['real_control']=trim_video(full,src,N,log)
            for w in ('aligned.wav','source_minus8.wav','source_plus8.wav'):trim_wav(d/w,N*640)
            for a in ARMS:row[a]=trim_video(media['r14']/man[(s,k,a)]['relative_path'],dest/(a+'.mkv'),N,log);(d/(a+'.mkv')).symlink_to(dest/(a+'.mkv'))
            trim_video(media['parent']/pman[(s,k,'frozen')]['relative_path'],d/'frozen.mkv',N,log)
            prep.append(row);save(out/'media_manifest.json',prep)
        status['verified_query_inputs']=len(prep);print(f'16 primary inputs verified; {len(ARMS)} arms and real control cut to the first {N} decoded frames.',flush=True)
        py,repo,uv=r.setup(work,out,pkgN,env,False)
        for kk,rel in [('yunet','face_detection_yunet/face_detection_yunet_2023mar.onnx'),('sface','face_recognition_sface/face_recognition_sface_2021dec.onnx')]:
            r.cmd(['curl','--fail','--location','--retry','2','--output',work/(kk+'.onnx'),'https://huggingface.co/opencv/opencv_zoo/resolve/main/models/'+rel],out/'weights.log');assert sha(work/(kk+'.onnx'))==json.loads((package/'protocol.json').read_text())['secondary']['sface_weights'][kk]
        av=work/'ap_cpu';al=out/'aperture_setup.log';r.cmd([uv,'venv','--python','3.10.22',av],al,env=env);r.cmd([uv,'pip','install','--python',av/'bin/python','numpy==1.26.4','opencv-contrib-python-headless==4.10.0.84'],al,env=env)
        r.cmd(['curl','--fail','--location','--retry','2','--output',work/'lbfmodel.yaml','https://raw.githubusercontent.com/kurnianggoro/GSOC2017/master/data/lbfmodel.yaml'],al);status['lbf_sha256']=sha(work/'lbfmodel.yaml')
        r.cmd([av/'bin/python',P/'aperture_r26.py',work,out,','.join(['real_control','frozen']+ARMS)],out/'aperture.log',env=env,timeout=20000);print('Aperture series completed.',flush=True)
        print(f'CPU geometry and identity scoring started ({len(ARMS)*len(tasks)} rows).',flush=True)
        r.cmd([py,geomN,pkgN,work,out,repo,private],out/'geometry.log',env=env,cwd=repo,timeout=36000)
        assert len(json.loads((out/'query_geometry_identity.json').read_text()))==len(ARMS)*len(tasks)
        print(f'Geometry completed; {len(ARMS)*len(tasks)} SyncNet tracks next.',flush=True)
        sync=work/'syncnet';sync.mkdir();commit=json.loads((package/'protocol.json').read_text())['sync']['commit'];slog=out/'sync_setup.log'
        r.cmd(['git','init',sync],slog);r.cmd(['git','-C',sync,'fetch','--depth','1','https://github.com/joonson/syncnet_python.git',commit],slog);r.cmd(['git','-C',sync,'checkout','--detach','FETCH_HEAD'],slog);assert subprocess.check_output(['git','-C',sync,'rev-parse','HEAD'],text=True).strip()==commit
        qp=json.loads((qual/'evaluator_provenance.json').read_text());assert sha(sync/'run_pipeline.py')==qp['original_pipeline_sha256'];shutil.copyfile(qual/'r781_pipeline.py',sync/'r781_pipeline.py');assert sha(sync/'r781_pipeline.py')==qp['patched_pipeline_sha256']
        for rel,h in qp['weights'].items():
            dd=sync/rel;dd.parent.mkdir(parents=True,exist_ok=True);r.cmd(['curl','--fail','--location','--retry','2','--output',dd,'https://www.robots.ox.ac.uk/~vgg/software/lipsync/data/'+Path(rel).name],slog);assert sha(dd)==h
        sv=work/'sync_cpu';r.cmd([uv,'venv','--python','3.10.22',sv],slog,env=env);spy=sv/'bin/python';pip=[uv,'pip','install','--python',spy];r.cmd(pip+['torch==2.0.1+cpu','torchvision==0.15.2+cpu','--index-url','https://download.pytorch.org/whl/cpu'],slog,env=env);r.cmd(pip+['numpy==1.23.5','scipy==1.11.4','opencv-python-headless==4.9.0.80','python_speech_features==0.6','scenedetect==0.6.7','tqdm==4.67.1','setuptools==80.10.2','wheel'],slog,env=env)
        save(work/'tasks.json',[dict(speaker=t['speaker'],query=t['query'],arms=ARMS+(['real_control'] if shard==1 else [])) for t in tasks]);sd=out/'sync';sd.mkdir();shutil.copyfile(pkgN/'source/sync_runner.py',sync/'r713_sync_runner.py')
        r.cmd([spy,sync/'r713_sync_runner.py',work,sd,sync,'15'],out/'sync_execution.log',env=env,cwd=sync,timeout=40000)
        r.cmd([spy,P/'analyze_r14.py',pkgN,out,str(N)],out/'analysis.log',env=env)
        status.update(status='scoring_complete',score_rows=len(ARMS)*len(tasks),sync_failures=len(json.loads((sd/'failures.json').read_text())))
    except Exception as e:
        status.update(error=repr(e),traceback=traceback.format_exc());print(status['traceback'],flush=True)
    finally:
        save(out/'status.json',status)
        files=sorted(f for f in out.rglob('*') if f.is_file() and f.name!='SHA256_CHECKSUMS.txt')
        (out/'SHA256_CHECKSUMS.txt').write_text(''.join(f'{sha(f)}  {f.relative_to(out).as_posix()}\n' for f in files))
        zp=output_root/(base+('_FINAL.zip' if status['status'].startswith('scoring_complete') else '_BLOCKED.zip'))
        with zipfile.ZipFile(zp,'w',zipfile.ZIP_DEFLATED) as z:
            for f in sorted(out.rglob('*')):
                if f.is_file():z.write(f,f.relative_to(out).as_posix())
        with zipfile.ZipFile(zp) as z:
            assert z.testzip() is None
            for l in z.read('SHA256_CHECKSUMS.txt').decode().splitlines():
                h,n=l.split(maxsplit=1);assert hashlib.sha256(z.read(n)).hexdigest()==h
        print(json.dumps(status,indent=2));print('Verified numerical archive:',zp,'SHA-256:',sha(zp),flush=True)
        if status['status'].startswith('scoring_complete'):shutil.rmtree(work,ignore_errors=True)
        else:print('Private scratch retained:',work,flush=True)
