"""CPU-only pre-generation control qualification. Private media in scratch only."""
import os, sys, json, hashlib, subprocess, shutil, zipfile, wave, traceback
from pathlib import Path
from uuid import uuid4
from decimal import Decimal

def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda:f.read(1<<20),b''):h.update(b)
    return h.hexdigest()
def save(p,v):Path(p).write_text(json.dumps(v,indent=2,allow_nan=False)+'\n')
def cmd(args,log,cwd=None,timeout=1800,env=None):
    with Path(log).open('a') as f:
        f.write('\nCOMMAND: '+repr(list(map(str,args)))+'\n');f.flush()
        try:subprocess.run(list(map(str,args)),stdout=f,stderr=subprocess.STDOUT,check=True,cwd=cwd,timeout=timeout,env=env)
        except Exception:
            print(Path(log).read_text(errors='replace')[-5000:],flush=True);raise

def verify_dir(d):
    listed=set()
    for l in (d/'SHA256_CHECKSUMS.txt').read_text().splitlines():
        h,n=l.split(maxsplit=1); assert n not in listed and sha(d/n)==h,n;listed.add(n)
    assert listed=={p.relative_to(d).as_posix() for p in d.rglob('*') if p.is_file() and p!=d/'SHA256_CHECKSUMS.txt'}
    return len(listed)
def probe_video(p):
    return json.loads(subprocess.check_output(['ffprobe','-v','error','-count_packets','-select_streams','v:0','-show_entries','stream=nb_read_packets,r_frame_rate,width,height','-of','json',str(p)],timeout=120))['streams'][0]
def extract_video(src,start,dst,log,seconds=8):
    # Seek from input time origin; normalize to CFR, preserve aspect ratio, use lossless intermediates.
    cmd(['ffmpeg','-nostdin','-y','-v','error','-ss',f'{start:.6f}','-i',src,'-map','0:v:0','-an','-t',str(seconds),'-vf','fps=25,scale=512:512:force_original_aspect_ratio=decrease:flags=lanczos,pad=512:512:(ow-iw)/2:(oh-ih)/2:black,setsar=1','-c:v','ffv1','-pix_fmt','bgr0',dst],log,timeout=240)
    s=probe_video(dst);assert (int(s['nb_read_packets']),s['r_frame_rate'],s['width'],s['height'])==(seconds*25,'25/1',512,512),s

def extract_audio(src,start,dst,log):
    cmd(['ffmpeg','-nostdin','-y','-v','error','-ss',f'{start:.6f}','-i',src,'-map','0:a:0','-vn','-t','8','-ac','1','-ar','16000','-c:a','pcm_s16le',dst],log,timeout=240)
    with wave.open(str(dst)) as w:assert (w.getnchannels(),w.getsampwidth(),w.getframerate(),w.getnframes())==(1,2,16000,128000),str(dst)
def prepare_task(t,root,work,out):
    sp,q=t['speaker'],t['query']; d=work/'av_clips'/sp/q;d.mkdir(parents=True,exist_ok=True)
    log=out/'media_preparation.log';src=root/t['path'];ref=root/t['reference_path']; start=t['start'];
    extract_video(src,start,d/'real_control.mkv',log)
    for name,shift in [('aligned',0),('source_minus8',-8),('source_plus8',8)]:extract_audio(src,start+shift/25,d/(name+'.wav'),log)
    # Static reference is an enrollment-only diagnostic, not a trained generator.
    enroll=d/'enroll.mkv'; extract_video(ref,t['reference_start'],enroll,log,2)
    png=d/'ref.png';cmd(['ffmpeg','-nostdin','-y','-v','error','-i',enroll,'-vf','select=eq(n\\,25)','-frames:v','1',png],log)
    cmd(['ffmpeg','-nostdin','-y','-v','error','-loop','1','-framerate','25','-i',png,'-t','8','-an','-c:v','ffv1','-pix_fmt','bgr0',d/'static_reference.mkv'],log)
    assert int(probe_video(d/'static_reference.mkv')['nb_read_packets'])==200
    return dict(speaker=sp,query=q,arms=['real_control','static_reference'],media_hashes={p.name:sha(p) for p in sorted(d.iterdir()) if p.suffix in ('.mkv','.wav','.png')})
def main(package,protocol_hash,input_root,output_root,dataset_root=''):
    package=Path(package);input_root=Path(input_root);output_root=Path(output_root); output_root.mkdir(parents=True,exist_ok=True)
    run=uuid4().hex[:8]; out=output_root/f'PrivFedTalk_R7_13_Q_{run}';out.mkdir();work=Path('/kaggle/temp')/out.name;work.mkdir(parents=True,exist_ok=False)
    status=dict(stage='R7.13-Q',status='blocked',protocol_sha256=protocol_hash,design_locked=False,generator_authorized=False,model_executed=False,generator_executed=False,evaluator_executed=False,optimizer_updates=0,confirmatory=False,scientific_go=False,federation=False)
    try:
        status['package_checksums_verified']=verify_dir(package)
        assert sha(package/'protocol.json')==protocol_hash; p=json.loads((package/'protocol.json').read_text());assert p['generator_authorized'] is False
        for n,h in p['implementation_hashes'].items():assert sha(package/n)==h,n
        for n in ('PROTOCOL.md','protocol.json','protocol_hashes.json','tasks.json','cross_session_attestation.json','approved_calibration_cohort.csv','Research_Tracker_A-F.md'):
            shutil.copyfile(package/n,out/n)
        for n in ('analysis.py','metric_definitions.py','sync_runner.py','qualify_cpu.py','sface_helpers.py'):shutil.copyfile(package/'source'/n,out/n)
        status['design_locked']=True
        roots=[Path(dataset_root)] if dataset_root else sorted({m.parent for m in input_root.rglob('source_manifest.csv') if (m.parent/'raw_av/full').is_dir()})
        assert len(roots)==1,'Attach only the original HDTF dataset or specify DATASET_ROOT'; root=roots[0]
        tasks=json.loads((package/'tasks.json').read_text());assert len(tasks)==20
        checks={t['path']:t['sha256'] for t in tasks};assert len(checks)==12
        for n,h in checks.items():assert sha(root/n)==h,n
        status['source_hashes_verified']=len(checks);print('Verified 12 source hashes; preparing real controls.',flush=True)
        task_rows=[]; media_fail=[]
        for t in tasks:
            try:task_rows.append(prepare_task(t,root,work,out))
            except Exception as e:media_fail.append(dict(speaker=t['speaker'],query=t['query'],error=repr(e)))
        save(out/'media_manifest.json',task_rows);save(out/'media_failures.json',media_fail);save(work/'tasks.json',task_rows)
        assert task_rows,'No real control media available'
        # Separate pinned CPU interpreter; no CUDA or generator setup.
        env=os.environ.copy();env.update(CUDA_VISIBLE_DEVICES='',MPLBACKEND='Agg',OMP_NUM_THREADS='4',MKL_NUM_THREADS='4')
        log=out/'setup.log';cmd([sys.executable,'-m','pip','install','uv'],log,env=env);uv=shutil.which('uv');assert uv
        cmd([uv,'python','install','3.10.22'],log,env=env);venv=work/'py310';cmd([uv,'venv','--python','3.10.22',venv],log,env=env);py=venv/'bin/python';pip=[uv,'pip','install','--python',py]
        cmd(pip+['torch==2.0.1+cpu','torchvision==0.15.2+cpu','--index-url','https://download.pytorch.org/whl/cpu'],log,env=env)
        cmd(pip+['numpy==1.23.5','scipy==1.11.4','opencv-python-headless==4.9.0.80','python_speech_features==0.6','scenedetect==0.6.7','tqdm==4.67.1','setuptools==80.10.2','wheel'],log,env=env)
        repo=work/'syncnet_python';repo.mkdir();commit=p['sync']['commit'];cmd(['git','init',repo],log);cmd(['git','-C',repo,'fetch','--depth','1','https://github.com/joonson/syncnet_python.git',commit],log);cmd(['git','-C',repo,'checkout','--detach','FETCH_HEAD'],log);assert subprocess.check_output(['git','-C',repo,'rev-parse','HEAD'],text=True).strip()==commit
        weights={'data/syncnet_v2.model':('syncnet_v2.model','961e8696f888fce4f3f3a6c3d5b3267cf5b343100b238e79b2659bff2c605442'),'detectors/s3fd/weights/sfd_face.pth':('sfd_face.pth','d54a87c2b7543b64729c9a25eafd188da15fd3f6e02f0ecec76ae1b30d86c491')}
        for rel,(name,h) in weights.items():
            path=repo/rel;path.parent.mkdir(parents=True,exist_ok=True);cmd(['curl','--fail','--location','--retry','2','--output',path,'https://www.robots.ox.ac.uk/~vgg/software/lipsync/data/'+name],log);assert sha(path)==h,rel
        old='command = ["ffmpeg", "-y", "-loglevel", "error", "-i", opt.videofile, "-qscale:v", "2", "-async", "1", "-r", "25",\n           os.path.join(opt.avi_dir, opt.reference, \'video.avi\')]'
        new='command = ["ffmpeg", "-y", "-loglevel", "error", "-i", opt.videofile, "-map", "0:v:0", "-map", "0:a:0",\n           "-c:v", "mpeg4", "-bf", "0", "-qscale:v", "2", "-fps_mode", "passthrough", "-c:a", "pcm_s16le",\n           os.path.join(opt.avi_dir, opt.reference, \'video.avi\')]'
        orig=(repo/'run_pipeline.py').read_text();assert orig.count(old)==1,'Pinned conversion anchor changed';patched=orig.replace(old,new);compile(patched,'r781_pipeline.py','exec');(repo/'r781_pipeline.py').write_text(patched);shutil.copyfile(repo/'r781_pipeline.py',out/'r781_pipeline.py');shutil.copyfile(package/'source/sync_runner.py',repo/'r713_sync_runner.py')
        save(out/'evaluator_provenance.json',dict(commit=commit,weights={k:sha(repo/k) for k in weights},original_pipeline_sha256=sha(repo/'run_pipeline.py'),patched_pipeline_sha256=sha(repo/'r781_pipeline.py'),device='CPU'))
        cmd([uv,'pip','freeze','--python',py],out/'pip_freeze.txt',env=env)
        status['evaluator_attempted']=True
        cmd([py,repo/'r713_sync_runner.py',work,out,repo,'15'],out/'syncnet_execution.log',cwd=repo,timeout=21600,env=env)
        status['evaluator_executed']=True
        rows=json.loads((out/'scores.json').read_text());fails=json.loads((out/'failures.json').read_text());lookup={(r['speaker'],r['query'],r['arm'],r['audio']):r for r in rows};assert len(lookup)==len(rows)
        qual=[]
        for t in tasks:
            sp,q=t['speaker'],t['query'];a,m,z=[lookup.get((sp,q,'real_control',v)) for v in ('aligned','source_minus8','source_plus8')];s=lookup.get((sp,q,'static_reference','aligned'));checks={};diag={};margin=None
            if all(x is not None for x in (a,m,z)):
                checks=dict(aligned_offset=abs(a['offset'])<=2,minus8=abs(m['offset']-a['offset']+8)<=2,plus8=abs(z['offset']-a['offset']-8)<=2)
                diag=dict(fixed_zero=a['interior_zero_distance']<min(m['interior_zero_distance'],z['interior_zero_distance']),static_confidence=a['confidence']>s['confidence'] if s else None)
                margin=(m['interior_zero_distance']+z['interior_zero_distance'])/2-a['interior_zero_distance']
            qual.append(dict(speaker=sp,query=q,passed=bool(checks and all(checks.values())),checks=checks,diagnostics=diag,real_margin=margin,score_available=bool(checks)))
        save(out/'qualification.json',qual); primary=[x for x in qual if x['query']!='cross'];speaker_pass={sp:all(x['passed'] for x in primary if x['speaker']==sp) for sp in sorted({x['speaker'] for x in primary})};save(out/'speaker_qualification.json',speaker_pass)
        status.update(status='qualification_complete' if all(x['passed'] for x in qual) and not fails and not media_fail else 'qualification_complete_with_flags',primary_queries=16,cross_session_queries=4,real_queries_scored=sum(x['score_available'] for x in qual),primary_queries_passed=sum(x['passed'] for x in primary),qualified_primary_speakers=sum(speaker_pass.values()),cross_queries_passed=sum(x['passed'] for x in qual if x['query']=='cross'),failed_tracks=len(fails),media_failures=len(media_fail))
    except Exception as e:status.update(error=repr(e),traceback=traceback.format_exc());print(status['traceback'])
    finally:
        # Export no media, raw frames, face vectors or track pickles. Scratch never enters ZIP.
        save(out/'status.json',status)
        (out/'Research_Tracker_A-F.md').write_text((package/'Research_Tracker_A-F.md').read_text()+'\nRuntime status: '+status['status']+'; generator remains blocked.\n')
        names=sorted(p for p in out.rglob('*') if p.is_file() and p.name!='SHA256_CHECKSUMS.txt');(out/'SHA256_CHECKSUMS.txt').write_text(''.join(f'{sha(p)}  {p.relative_to(out).as_posix()}\n' for p in names))
        suffix='BLOCKED' if status['status']=='blocked' else 'FINAL';archive=output_root/(out.name+'_'+suffix+'.zip')
        with zipfile.ZipFile(archive,'w',zipfile.ZIP_DEFLATED) as z:
            for f in sorted(out.rglob('*')):
                if f.is_file():z.write(f,f.relative_to(out).as_posix())
        with zipfile.ZipFile(archive) as z:
            assert z.testzip() is None
            for l in z.read('SHA256_CHECKSUMS.txt').decode().splitlines():h,n=l.split(maxsplit=1);assert hashlib.sha256(z.read(n)).hexdigest()==h
        print(json.dumps(status,indent=2));print('Verified archive:',archive,'SHA-256:',sha(archive))
        shutil.rmtree(work,ignore_errors=True)
