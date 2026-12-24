"""R19-A CPU scoring of one shard. R15 scorer with counted substitutions; see R19A_SCORING_NOTE.md."""
import sys,os,json,csv,glob,time,shutil,subprocess,hashlib,zipfile,wave,importlib.util
from pathlib import Path
HERE=Path(__file__).resolve().parent;SHARD,NSH=int(sys.argv[1]),int(sys.argv[2]);INP=Path(sys.argv[3]);WK=Path(sys.argv[4]);TMP=Path(sys.argv[5]);DRY='--dry' in sys.argv
N=197;C=json.loads((HERE/'config.json').read_text());T0=time.time()
OUT=WK/f'PrivFedTalk_R19A_SCORE_shard{SHARD}';OUT.mkdir(parents=True);W=TMP/'r19s';shutil.rmtree(W,ignore_errors=True);W.mkdir(parents=True)
def say(*a):print(f'[{(time.time()-T0)/60:6.1f} min]',*a,flush=True)
def sha(p):
    h=hashlib.sha256()
    with open(p,'rb') as f:
        for b in iter(lambda:f.read(1<<20),b''):h.update(b)
    return h.hexdigest()
def save(p,x):Path(p).write_text(json.dumps(x,indent=1,allow_nan=False)+'\n')
def sub(p,pairs):
    t=p.read_text()
    for a,b in pairs:
        assert t.count(a)==1,(p.name,a,t.count(a));t=t.replace(a,b)
    p.write_text(t);return sha(p)
def ff(*a):subprocess.run(['ffmpeg','-nostdin','-y','-v','error',*map(str,a)],check=True,timeout=900,stderr=open(OUT/'ffmpeg.log','a'))
def fh(p):
    t=subprocess.check_output(['ffmpeg','-nostdin','-v','error','-i',str(p),'-map','0:v:0','-an','-f','framemd5','-'],text=True,timeout=300)
    return [l.rsplit(',',1)[1].strip() for l in t.splitlines() if l and not l.startswith('#')]
def trim(src,dst):
    full=fh(src);assert len(full)>=N,(str(src),len(full));m='stream_copy'
    ff('-i',src,'-map','0:v:0','-frames:v',N,'-c:v','copy','-an',dst)
    if fh(dst)!=full[:N]:
        dst.unlink();m='ffv1';ff('-i',src,'-map','0:v:0','-frames:v',N,'-c:v','ffv1','-level','3','-an',dst)
    assert fh(dst)==full[:N],('trim mismatch',str(src));return dict(native=len(full),method=m)
P=W/'pkg';zipfile.ZipFile(HERE/'pkg.zip').extractall(P);assert sha(HERE/'pkg.zip')==C['pkg_sha256']
spec=importlib.util.spec_from_file_location('r713',P/'run.py');R=importlib.util.module_from_spec(spec);spec.loader.exec_module(R)
D=W/'design';zipfile.ZipFile(P/'design.zip').extractall(D);patched={}
patched['metric_definitions']=sub(D/'source/metric_definitions.py',[('if len(x)!=200 or len(y)!=200','if len(x)!=197 or len(y)!=197'),('p.shape==(200,20,2)','p.shape==(197,20,2)'),('x.shape==(195,31)','x.shape==(192,31)')])
patched['sync_runner']=sub(D/'source/sync_runner.py',[('(1,2,16000,128000)','(1,2,16000,126080)'),('assert len(frames)==200 and int(converted["nb_read_packets"])==200','assert len(frames)==197 and int(converted["nb_read_packets"])==197'),('np.array_equal(fr,np.arange(200))','np.array_equal(fr,np.arange(197))'),('==(200,"25/1",224,224)','==(197,"25/1",224,224)'),('glob("*.jpg")))==200','glob("*.jpg")))==197'),('d.shape==(195,2*VSHIFT+1)','d.shape==(192,2*VSHIFT+1)'),('frames=200,windows','frames=197,windows'),('if arm=="static_reference" else','if True else')])
patched['score_geometry']=sub(P/'score_geometry.py',[("labels=['frozen','lora42','lora123','lora2026'];samples=list(range(8,199,10));assert len(samples)==20","samples=list(range(8,197,10));assert len(samples)==19"),("sp,q=t['speaker'],t['query'];d=work","sp,q=t['speaker'],t['query'];labels=t['arms'];d=work"),('assert j==200,(str(p),j)','assert j==197,(str(p),j)'),('if validn==200 else None','if validn==197 else None'),('==len(gp)==len(rp)==200:','==len(gp)==len(rp)==197:'),("arm='frozen' if label=='frozen' else 'lora';seed=None if arm=='frozen' else int(label[4:]);","arm=label;seed=None;")])
compile((P/'score_geometry.py').read_text(),'g','exec');compile((D/'source/sync_runner.py').read_text(),'s','exec')
# comparator media
ms=sorted(INP.rglob('PrivFedTalk_R19A_PRIVATE_MEDIA.zip'));cm=W/'cm'
if ms:zipfile.ZipFile(ms[0]).extractall(cm)
else:cm=next(p.parents[3] for p in INP.rglob('wav2lip.mp4'))
man=json.loads(next(cm.rglob('render_manifest.json')).read_text());M={(r['speaker'][-3:],r['model']):r for r in man if r['valid'] and r['model']!='keysync'}
for r in M.values():assert sha(cm/r['relative_path'])==r['sha256']
say('comparator clips verified',len(M))
sps=[s for s in C['speakers'] if any((s,m) in M for m in C['models'])][SHARD::NSH];say('speakers',sps)
fr={}
for f in INP.rglob('renders/HDTF_CONFIRM_*/query1/frozen.mkv'):fr.setdefault(f.parts[-3][-3:],f.parents[3])
for p in INP.rglob('*PRIVATE_MEDIA*'):
    if p.is_file() and 'R19A' not in p.name and zipfile.is_zipfile(p):
        for n in zipfile.ZipFile(p).namelist():
            if n.endswith('/query1/frozen.mkv'):fr.setdefault(n.split('/')[-3][-3:],p)
co={r['speaker'][-3:]:r for r in csv.DictReader(open(sorted(INP.rglob('private_cohort.csv'))[0]))}
priv=W/'private';priv.mkdir();geo=[];tasks=[];prep=[];STY=['frozen','lora42','lora123','lora2026']
for s in sps:
    sp='HDTF_CONFIRM_'+s;r=co[s];src=r['source_path']
    if not os.path.exists(src):src=str(next(INP.rglob(os.path.basename(src))))
    d=W/'av_clips'/sp/'query1';d.mkdir(parents=True);dst=priv/'renders'/sp/'query1';dst.mkdir(parents=True)
    vf=lambda a,n:f'fps=25:start_time=0,trim=start_frame={a}:end_frame={a+n},setpts=PTS-STARTPTS,scale=512:512:force_original_aspect_ratio=decrease:flags=lanczos,pad=512:512:(ow-iw)/2:(oh-ih)/2:black,setsar=1'
    q=int(r['query1_start_frame']);a=int(r['enrollment_start_frame']);full=d/'full.mkv';en=d/'enroll.mkv'
    for o,st,n in ((full,q,200),(en,a,50)):ff('-copyts','-i',src,'-map','0:v:0','-an','-vf',vf(st,n),'-frames:v',n,'-fps_mode','passthrough','-c:v','ffv1','-pix_fmt','bgr0',o)
    ff('-i',en,'-vf','select=eq(n\\,25)','-frames:v','1',d/'ref.png')
    ff('-copyts','-i',src,'-map','0:a:0','-vn','-af',f'aresample=16000:async=0,atrim=start_sample={q*640}:end_sample={q*640+128000},asetpts=N/SR/TB','-ac','1','-ar','16000','-c:a','pcm_s16le',d/'aligned.wav')
    assert [sha(d/'ref.png'),sha(d/'aligned.wav')]==C['input_sha256'][s],('input bytes',s)
    row=dict(speaker=sp,real_control=trim(full,d/'real_control.mkv'));full.unlink();en.unlink()
    with wave.open(str(d/'aligned.wav')) as w:data=w.readframes(N*640)
    with wave.open(str(d/'aligned.wav'),'wb') as w:w.setnchannels(1);w.setsampwidth(2);w.setframerate(16000);w.writeframes(data)
    root=fr[s];z=zipfile.ZipFile(root) if Path(root).is_file() else None
    rd=lambda n:z.read(n) if z else (Path(root)/n).read_bytes()
    geo.append(next(g for g in json.loads(rd('reference_geometry.json')) if g['speaker']==sp));rm={(x['speaker'],x['query'],x['arm']):x for x in json.loads(rd('render_manifest.json'))}
    arms=STY+[m for m in C['models'] if (s,m) in M]
    for m in arms:
        t=W/'t.bin'
        if m in STY:x=rm[(sp,'query1',m)];t.write_bytes(rd(x['relative_path']));assert sha(t)==x['sha256']
        else:shutil.copyfile(cm/M[(s,m)]['relative_path'],t)
        row[m]=trim(t,dst/(m+'.mkv'));(d/(m+'.mkv')).symlink_to(dst/(m+'.mkv'))
    prep.append(row);save(OUT/'media_preparation.json',prep);tasks.append(dict(speaker=sp,query='query1',arms=arms));say('prepared',s,len(arms),'arms')
save(priv/'reference_geometry.json',geo);save(D/'tasks.json',tasks);save(W/'tasks.json',tasks)
save(OUT/'status.json',dict(shard=SHARD,speakers=sps,window=N,patched_sha256=patched,note_sha256=sha(HERE/'R19A_SCORING_NOTE.md'),status='prepared'))
if DRY:sys.exit(0)
env=dict(os.environ,CUDA_VISIBLE_DEVICES='',MPLBACKEND='Agg',PYTHONDONTWRITEBYTECODE='1',OMP_NUM_THREADS='4',MKL_NUM_THREADS='4');env.pop('PYTHONHOME',None)
py,repo,uv=R.setup(W,OUT,D,env,False);say('environment ready')
for k,rel in (('yunet','face_detection_yunet/face_detection_yunet_2023mar.onnx'),('sface','face_recognition_sface/face_recognition_sface_2021dec.onnx')):
    R.cmd(['curl','--fail','--location','--retry','2','--output',W/(k+'.onnx'),'https://huggingface.co/opencv/opencv_zoo/resolve/main/models/'+rel],OUT/'weights.log');assert sha(W/(k+'.onnx'))==json.loads((D/'protocol.json').read_text())['secondary']['sface_weights'][k]
p=subprocess.Popen([str(py),'-u',str(P/'score_geometry.py'),str(D),str(W),str(OUT),str(repo),str(priv)],env=env,cwd=repo,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True)
with open(OUT/'geometry.log','w') as f:
    for l in p.stdout:
        f.write(l)
        if l.startswith('Scored'):say(l.strip())
assert p.wait()==0,open(OUT/'geometry.log').read()[-3000:]
sl=OUT/'sync_setup.log';S=W/'syncnet';S.mkdir();commit=json.loads((D/'protocol.json').read_text())['sync']['commit']
for a in (['init',S],['-C',S,'fetch','--depth','1','https://github.com/joonson/syncnet_python.git',commit],['-C',S,'checkout','--detach','FETCH_HEAD']):R.cmd(['git',*a],sl)
Q=W/'qual';zipfile.ZipFile(P/'qualification.zip').extractall(Q) if (P/'qualification.zip').exists() else None
Q=P/'qualification' if (P/'qualification').is_dir() else Q
qp=json.loads((Q/'evaluator_provenance.json').read_text());assert sha(S/'run_pipeline.py')==qp['original_pipeline_sha256'];shutil.copyfile(Q/'r781_pipeline.py',S/'r781_pipeline.py');assert sha(S/'r781_pipeline.py')==qp['patched_pipeline_sha256']
for rel,h in qp['weights'].items():
    x=S/rel;x.parent.mkdir(parents=True,exist_ok=True);R.cmd(['curl','--fail','--location','--retry','2','--output',x,'https://www.robots.ox.ac.uk/~vgg/software/lipsync/data/'+Path(rel).name],sl);assert sha(x)==h
v=W/'sync_cpu';R.cmd([uv,'venv','--python','3.10.22',v],sl,env=env);spy=v/'bin/python';pip=[uv,'pip','install','--python',spy]
R.cmd(pip+['torch==2.0.1+cpu','torchvision==0.15.2+cpu','--index-url','https://download.pytorch.org/whl/cpu'],sl,env=env);R.cmd(pip+['numpy==1.23.5','scipy==1.11.4','opencv-python-headless==4.9.0.80','python_speech_features==0.6','scenedetect==0.6.7','tqdm==4.67.1','setuptools==80.10.2','wheel'],sl,env=env)
sd=OUT/'sync';sd.mkdir();shutil.copyfile(D/'source/sync_runner.py',S/'r713_sync_runner.py');say('SyncNet starts')
R.cmd([spy,S/'r713_sync_runner.py',W,sd,S,'15'],OUT/'sync_execution.log',env=env,cwd=S,timeout=36000)
st=json.loads((OUT/'status.json').read_text());st.update(status='scoring_complete',rows=len(json.loads((OUT/'query_geometry_identity.json').read_text())),expected_rows=sum(len(t['arms']) for t in tasks),geometry_failures=len(json.loads((OUT/'geometry_failures.json').read_text())),sync_failures=len(json.loads((sd/'failures.json').read_text())),seconds=time.time()-T0);save(OUT/'status.json',st)
z=WK/f'PrivFedTalk_R19A_SCORE_shard{SHARD}.zip'
with zipfile.ZipFile(z,'w',zipfile.ZIP_DEFLATED) as f:
    for x in sorted(OUT.rglob('*')):
        if x.is_file():f.write(x,x.relative_to(WK))
shutil.rmtree(OUT);say(json.dumps(st));say('archive',z.name,sha(z))
