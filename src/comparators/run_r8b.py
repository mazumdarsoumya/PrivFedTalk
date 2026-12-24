"""R8-B: frozen modern comparators (LatentSync 1.5, Wav2Lip) on the R7.13 calibration queries.
Private offline inference; exploratory comparator qualification for Phase 3B; not confirmatory."""
import os,sys,json,hashlib,zipfile,subprocess,shutil,tempfile,time,traceback,importlib.util
from pathlib import Path
from uuid import uuid4
sys.dont_write_bytecode=True
P=Path(__file__).resolve().parent
def sha(p):
    h=hashlib.sha256()
    with Path(p).open("rb") as f:
        for b in iter(lambda:f.read(1<<20),b""):h.update(b)
    return h.hexdigest()
def save(p,x):Path(p).write_text(json.dumps(x,indent=2,allow_nan=False)+"\n")
def load(p,n):
    s=importlib.util.spec_from_file_location(n,p);m=importlib.util.module_from_spec(s);s.loader.exec_module(m);return m
def verify(d):
    rows=[l.split(maxsplit=1) for l in (d/"SHA256_CHECKSUMS.txt").read_text().splitlines()]
    names=[n for h,n in rows];assert len(names)==len(set(names))
    assert set(names)=={f.relative_to(d).as_posix() for f in d.rglob("*") if f.is_file() and f!=d/"SHA256_CHECKSUMS.txt"}
    for h,n in rows:assert sha(d/n)==h,n
    return len(rows)
def unpack(p,d,expected=None):
    if expected:assert sha(p)==expected,p
    with zipfile.ZipFile(p) as z:
        assert z.testzip() is None and len(z.namelist())==len(set(z.namelist()))
        assert all(not n.startswith("/") and ".." not in Path(n).parts for n in z.namelist())
        z.extractall(d)
    return verify(d)
def archive(d,p,compression=zipfile.ZIP_DEFLATED):
    files=sorted(f for f in d.rglob("*") if f.is_file() and f!=d/"SHA256_CHECKSUMS.txt")
    (d/"SHA256_CHECKSUMS.txt").write_text("".join(f"{sha(f)}  {f.relative_to(d).as_posix()}\n" for f in files))
    with zipfile.ZipFile(p,"w",compression,allowZip64=True) as z:
        for f in sorted(d.rglob("*")):
            if f.is_file():z.write(f,f.relative_to(d).as_posix())
    with zipfile.ZipFile(p) as z:
        assert z.testzip() is None
        for line in z.read("SHA256_CHECKSUMS.txt").decode().splitlines():
            h,n=line.split(maxsplit=1);hh=hashlib.sha256()
            with z.open(n) as f:
                for b in iter(lambda:f.read(1<<20),b""):hh.update(b)
            assert hh.hexdigest()==h,n
    return sha(p)
def cmd(args,log,env=None,cwd=None,timeout=3600):
    args=list(map(str,args))
    with Path(log).open("a") as f:
        f.write("\nCOMMAND "+repr(args)+"\n");f.flush()
        subprocess.run(args,stdout=f,stderr=subprocess.STDOUT,env=env,cwd=cwd,check=True,timeout=timeout)
def probe(path):
    x=json.loads(subprocess.check_output(["ffprobe","-v","error","-count_frames","-select_streams","v:0","-show_entries","stream=nb_read_frames,width,height,r_frame_rate,avg_frame_rate","-of","json",str(path)],timeout=180))
    s=x["streams"][0];return dict(frames=int(s["nb_read_frames"]),width=s["width"],height=s["height"],fps=s["r_frame_rate"],avg_fps=s["avg_frame_rate"])
def prepare_inputs(p,work,out,input_root,dataset_root):
    """Identical to R8-A: rebuild the exact R7.13 ref.png and aligned.wav bytes and verify them."""
    parent=work/"parent";unpack(P/"parent_implementation.zip",parent,p["parent_implementation_archive_sha256"])
    ip=json.loads((parent/"implementation.json").read_text())
    design=work/"design";amend=work/"amend"
    unpack(parent/"design.zip",design,ip["design_sha256"]);unpack(parent/"amendment.zip",amend,ip["amendment_sha256"])
    assert sha(design/"protocol.json")=="9a5f6b5a9b544ffdf0324d01a5ec3d3b5d59dde71c98dd491dce949cf289f029"
    qual=parent/"qualification";qs=json.loads((qual/"status.json").read_text())
    assert qs["status"]=="qualification_complete" and qs["real_queries_scored"]==20
    tasks=json.loads((design/"tasks.json").read_text());assert len(tasks)==20
    proof={(x["speaker"],x["query"]):x["media_hashes"] for x in json.loads((qual/"media_manifest.json").read_text())}
    roots=[Path(dataset_root)] if dataset_root else sorted({x.parent for x in Path(input_root).rglob("source_manifest.csv") if (x.parent/"raw_av/full").is_dir()})
    assert len(roots)==1,"Attach original HDTF dataset";root=roots[0]
    checks={t["path"]:t["sha256"] for t in tasks}
    for t in tasks:assert checks[t["reference_path"]]==t["reference_sha256"]
    assert len(checks)==12
    for n,h in checks.items():assert sha(root/n)==h,n
    q=load(design/"source/qualify_cpu.py","q_media");load(amend/"media_extract_v13.py","q_amend").install(q,amend)
    inputs=work/"inputs";inputs.mkdir();media=[]
    for t in tasks:
        sp,qu=t["speaker"],t["query"];d=inputs/sp/qu;d.mkdir(parents=True);log=out/"media.log"
        q.extract_video(root/t["reference_path"],t["reference_start"],d/"enroll.mkv",log,2)
        q.cmd(["ffmpeg","-nostdin","-y","-v","error","-i",d/"enroll.mkv","-vf","select=eq(n\\,25)","-frames:v","1",d/"ref.png"],log)
        q.extract_audio(root/t["path"],t["start"],d/"aligned.wav",log)
        assert sha(d/"ref.png")==proof[(sp,qu)]["ref.png"];assert sha(d/"aligned.wav")==proof[(sp,qu)]["aligned.wav"]
        (d/"enroll.mkv").unlink()
        # Static enrollment video for video-to-video dubbers: 200 identical frames of ref.png, 25 fps, lossless.
        cmd(["ffmpeg","-nostdin","-y","-v","error","-loop","1","-i",d/"ref.png","-frames:v","200","-r","25","-c:v","libx264","-qp","0","-pix_fmt","yuv444p",d/"static.mp4"],log)
        media.append(dict(speaker=sp,query=qu,reference_sha256=sha(d/"ref.png"),audio_sha256=sha(d/"aligned.wav"),static_video_sha256=sha(d/"static.mp4")))
    save(out/"input_manifest.json",media);return tasks,inputs,len(media)
def make_venv(work,name,pyver,log,env):
    cmd([sys.executable,"-m","pip","install","-q","uv"],log,env);uv=shutil.which("uv");assert uv
    cmd([uv,"python","install",pyver],log,env);venv=work/f"venv_{name}";cmd([uv,"venv","--python",pyver,venv],log,env)
    return uv,venv/"bin/python",[uv,"pip","install","--python",venv/"bin/python"]
def clone(repo_url,dst,commit,log,env):
    dst.mkdir();cmd(["git","init",dst],log,env)
    cmd(["git","-C",dst,"fetch","--depth","1",repo_url,commit or "HEAD"],log,env);cmd(["git","-C",dst,"checkout","--detach","FETCH_HEAD"],log,env)
    return subprocess.check_output(["git","-C",dst,"rev-parse","HEAD"],text=True).strip()
def setup_latentsync(p,work,out,env):
    c=p["comparators"]["latentsync15"];log=out/"setup_latentsync15.log"
    uv,py,pip=make_venv(work,"ls","3.10.13",log,env);repo=work/"LatentSync"
    head=clone(c["repository"],repo,c.get("commit"),log,env)
    req=(repo/"requirements.txt").read_text().splitlines();patched=[];changes=[]
    for line in req:
        name=line.split("==")[0].strip().lower()
        if name in c.get("requirement_overrides",{}):
            patched.append(c["requirement_overrides"][name]);changes.append(dict(original=line,replacement=c["requirement_overrides"][name]))
        else:patched.append(line)
    (work/"latentsync_requirements_patched.txt").write_text("\n".join(patched)+"\n")
    save(out/"dependency_amendments_latentsync15.json",dict(reason="original pin not resolvable on Kaggle (uv: no matching version)",changes=changes))
    cmd(pip+["-r",work/"latentsync_requirements_patched.txt"],log,env,timeout=5400)
    cmd(pip+["huggingface_hub"],log,env)
    dl=f"from huggingface_hub import hf_hub_download as d\nfor f in {c['hf_files']!r}: d(repo_id={c['hf_repo']!r},filename=f,local_dir={str(repo/'checkpoints')!r})"
    cmd([py,"-c",dl],log,env,timeout=3600)
    cands=[x for x in c["unet_config_candidates"] if (repo/x).is_file()]
    assert cands,f"No LatentSync 1.5 UNet config at commit {head}: {c['unet_config_candidates']}"
    w={f:sha(repo/"checkpoints"/f) for f in c["hf_files"]}
    cmd([uv,"pip","freeze","--python",py],out/"pip_freeze_latentsync15.txt",env)
    return dict(py=py,repo=repo,head=head,weights=w,unet_config=cands[0])
def run_latentsync(p,s,d,dst,log,env):
    c=p["comparators"]["latentsync15"]
    args=[s["py"],"-m","scripts.inference","--unet_config_path",s["unet_config"],"--inference_ckpt_path","checkpoints/latentsync_unet.pt",
          "--inference_steps",str(c["inference_steps"]),"--guidance_scale",str(c["guidance_scale"]),"--seed",str(p["seed"]),
          "--video_path",d/"static.mp4","--audio_path",d/"aligned.wav","--video_out_path",dst]
    cmd(args,log,env,cwd=s["repo"],timeout=1800)
def setup_wav2lip(p,work,out,env,ckpt):
    c=p["comparators"]["wav2lip"];log=out/"setup_wav2lip.log"
    uv,py,pip=make_venv(work,"w2l","3.8.19",log,env);repo=work/"Wav2Lip"
    head=clone(c["repository"],repo,c.get("commit"),log,env)
    cmd(pip+["torch==2.0.1+cu118","torchvision==0.15.2+cu118","--index-url","https://download.pytorch.org/whl/cu118"],log,env,timeout=3600)
    cmd(pip+c["pip"],log,env,timeout=3600)
    s3=repo/"face_detection/detection/sfd/s3fd.pth";cmd(["curl","-fL","--retry","2","-o",s3,c["s3fd_url"]],log,env);assert s3.stat().st_size>50_000_000
    target=repo/"checkpoints/wav2lip_gan.pth";target.parent.mkdir(exist_ok=True)
    if ckpt:shutil.copyfile(ckpt,target)
    else:
        cmd(pip+["gdown==5.2.0"],log,env);cmd([py,"-m","gdown","--fuzzy",c["checkpoint_drive_url"],"-O",target],log,env)
    assert target.stat().st_size>100_000_000,"Wav2Lip GAN checkpoint missing; attach it as a dataset and set WAV2LIP_CHECKPOINT"
    cmd([uv,"pip","freeze","--python",py],out/"pip_freeze_wav2lip.txt",env)
    return dict(py=py,repo=repo,head=head,weights={"wav2lip_gan.pth":sha(target),"s3fd.pth":sha(s3)})
W2L_WRAPPER="""import sys,runpy,torch
_orig=torch.load
def _load(f,*a,**k):
    try:
        m=torch.jit.load(f,map_location='cpu')
        print('PRIVFEDTALK: TorchScript checkpoint detected; using its state_dict',flush=True)
        return {'state_dict':m.state_dict()}
    except Exception:
        return _orig(f,*a,**k)
torch.load=_load
repo=sys.argv.pop(1);sys.path.insert(0,repo);sys.argv[0]=repo+'/inference.py'
runpy.run_path(sys.argv[0],run_name='__main__')
"""
def run_wav2lip(p,s,d,dst,log,env):
    w=Path(s["repo"]).parent/"w2l_torchscript_wrapper.py"
    if not w.exists():w.write_text(W2L_WRAPPER)
    args=[s["py"],w,s["repo"],"--checkpoint_path","checkpoints/wav2lip_gan.pth","--face",d/"static.mp4","--audio",d/"aligned.wav","--outfile",dst,"--fps","25","--nosmooth"]
    cmd(args,log,env,cwd=s["repo"],timeout=1800)
def main(input_root,output_root,dataset_root="",models=("latentsync15","wav2lip"),wav2lip_checkpoint=""):
    output_root=Path(output_root);output_root.mkdir(parents=True,exist_ok=True)
    run=uuid4().hex[:8];name=f"PrivFedTalk_R8_B_{run}";out=output_root/name;out.mkdir()
    scratch=Path("/kaggle/temp");scratch.mkdir(parents=True,exist_ok=True)
    work=Path(tempfile.mkdtemp(prefix=name+"_",dir=scratch));private=work/"private";private.mkdir()
    st=dict(stage="R8-B",status="blocked",run_id=run,optimizer_updates=0,confirmatory=False,scientific_go=False,federation=False,models=list(models),planned_renders=20*len(models),valid_renders=0,attempted=0)
    records=[];setups={}
    env=os.environ.copy();env.update(CUDA_VISIBLE_DEVICES="0",PYTHONDONTWRITEBYTECODE="1",PYTHONHASHSEED="42",MPLBACKEND="Agg",OMP_NUM_THREADS="4",MKL_NUM_THREADS="4")
    env.pop("PYTHONHOME",None);env.pop("PYTHONPATH",None)
    try:
        st["package_checksums_verified"]=verify(P);p=json.loads((P/"protocol.json").read_text());st["protocol_sha256"]=sha(P/"protocol.json")
        for n in ("protocol.json","PROTOCOL.md"):shutil.copyfile(P/n,out/n)
        devices=subprocess.check_output(["nvidia-smi","--query-gpu=name,memory.total","--format=csv,noheader"],text=True).splitlines()
        assert devices and "T4" in devices[0],devices;save(out/"gpu_inventory.json",dict(visible_devices=devices,active_device=0))
        tasks,inputs,n=prepare_inputs(p,work,out,input_root,dataset_root);st["verified_query_inputs"]=n;st["source_hashes_verified"]=12
        print("20 fixed R7.13 reference/audio inputs verified.",flush=True)
        for m in models:
            try:
                setups[m]=setup_latentsync(p,work,out,env) if m=="latentsync15" else setup_wav2lip(p,work,out,env,wav2lip_checkpoint)
                st[f"{m}_setup"]="ok";print(m,"setup ok, commit",setups[m]["head"],flush=True)
            except Exception as e:
                st[f"{m}_setup"]="failed: "+repr(e);print(m,"SETUP FAILED; see setup log",repr(e),flush=True)
        save(out/"model_provenance.json",{m:dict(commit=s["head"],weight_sha256=s["weights"],unet_config=s.get("unet_config")) for m,s in setups.items()})
        for m,s in setups.items():
            mrecs=[]
            for t in tasks:
                sp,qu=t["speaker"],t["query"];d=inputs/sp/qu
                res=work/"results"/m/sp/qu;res.mkdir(parents=True);raw=res/"out.mp4"
                rec=dict(model=m,speaker=sp,query=qu,reference_sha256=sha(d/"ref.png"),audio_sha256=sha(d/"aligned.wav"),valid=False);t0=time.monotonic()
                try:
                    (run_latentsync if m=="latentsync15" else run_wav2lip)(p,s,d,raw,out/f"{m}_{sp}_{qu}.log",env)
                    rec.update(probe(raw));target=private/"renders"/sp/qu/f"{m}.mp4";target.parent.mkdir(parents=True,exist_ok=True)
                    shutil.copyfile(raw,target);rec.update(relative_path=target.relative_to(private).as_posix(),sha256=sha(target))
                    g=p["native_frames_accepted"];rec["valid"]=g[0]<=rec["frames"]<=g[1] and rec["avg_fps"]=="25/1" and rec["width"]==512 and rec["height"]==512
                    if not rec["valid"]:rec["error"]="frame count or rate differs; retained privately; no repair"
                except Exception as e:rec["error"]=repr(e)
                rec["seconds"]=time.monotonic()-t0;records.append(rec);mrecs.append(rec)
                save(out/"render_manifest.json",records);st.update(attempted=len(records),valid_renders=sum(r["valid"] for r in records))
                print(m,sp,qu,"PASS" if rec["valid"] else rec.get("error"),round(rec["seconds"],1),"s",flush=True)
                if len(mrecs)==2 and not any(r["valid"] for r in mrecs):st[f"{m}_first_two_failed"]=True;break
        ok=len(setups)==len(models) and len(records)==20*len(models) and all(r["valid"] for r in records)
        st["status"]="generation_complete" if ok else "generation_partial"
    except Exception as e:
        st.update(error=repr(e),traceback=traceback.format_exc());print(st["traceback"],flush=True)
    finally:
        save(out/"render_manifest.json",records)
        if any("relative_path" in r for r in records):
            save(private/"render_manifest.json",records);save(private/"provenance.json",st)
            pp=output_root/(name+"_PRIVATE_MEDIA.bin");st["private_archive_sha256"]=archive(private,pp,zipfile.ZIP_STORED);st["private_archive_name"]=pp.name
        save(out/"status.json",st)
        zp=output_root/(name+("_FINAL.zip" if st["status"]=="generation_complete" else "_BLOCKED.zip" if st["status"]=="blocked" else "_PROGRESS.zip"))
        print(json.dumps(st,indent=2),flush=True);print("Verified metadata archive:",zp,"SHA-256:",archive(out,zp),flush=True)
