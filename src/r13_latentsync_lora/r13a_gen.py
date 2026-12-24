"""R13-A GEN: R7.13 adapter on LatentSync 1.5, 8 calibration speakers, 20 queries, per adapter seed.
Train (unmerged adapter, 256 updates) on the R7.13 60 s support; render with the adapter merged into the weights,
using R8-B's exact inference command. Exploratory calibration; no scoring here; private media only in PRIVATE_MEDIA.bin."""
import os,sys,json,shutil,tempfile,subprocess,traceback,time,zipfile,importlib.util,re,hashlib
from pathlib import Path
from uuid import uuid4
from concurrent.futures import ThreadPoolExecutor
sys.dont_write_bytecode=True
P=Path(__file__).resolve().parent
def load(p,n):
    s=importlib.util.spec_from_file_location(n,p);m=importlib.util.module_from_spec(s);s.loader.exec_module(m);return m
r8=load(P/"run_r8b.py","run_r8b");sha,save,cmd,archive,verify,probe=r8.sha,r8.save,r8.cmd,r8.archive,r8.verify,r8.probe
def main(input_root,output_root,seeds):
    input_root=Path(input_root);output_root=Path(output_root);output_root.mkdir(parents=True,exist_ok=True)
    run=uuid4().hex[:8];name=f"PrivFedTalk_R13_A_GEN_{run}";out=output_root/name;out.mkdir()
    scratch=Path("/kaggle/temp");scratch.mkdir(parents=True,exist_ok=True);work=Path(tempfile.mkdtemp(prefix=name+"_",dir=scratch));private=work/"private";private.mkdir()
    st=dict(stage="R13-A-GEN",status="blocked",run_id=run,seeds=list(seeds),scored=False,confirmatory=False,scientific_go=False,federation=False,checks={});C=st["checks"]
    env=os.environ.copy();env.update(PYTHONDONTWRITEBYTECODE="1",PYTHONHASHSEED="42",MPLBACKEND="Agg",OMP_NUM_THREADS="4",MKL_NUM_THREADS="4");env.pop("PYTHONHOME",None);env.pop("PYTHONPATH",None)
    records=[];trains=[]
    try:
        st["package_checksums_verified"]=verify(P);p=json.loads((P/"protocol.json").read_text());st["protocol_sha256"]=sha(P/"protocol.json")
        assert set(seeds)<=set(p["seeds"]) and len(seeds)>0,seeds
        for n in ("protocol.json","PROTOCOL.md"):shutil.copyfile(P/n,out/n)
        dev=subprocess.check_output(["nvidia-smi","--query-gpu=name,memory.total","--format=csv,noheader"],text=True).splitlines();assert dev and all("T4" in x for x in dev),dev
        gpus=list(range(min(2,len(dev))));save(out/"gpu_inventory.json",dict(devices=dev,used=gpus))
        tasks,inputs,n=r8.prepare_inputs(p["r8b"],work,out,input_root,"");C["query_inputs_verified"]=n
        parent=work/"parent";des=work/"design";am=work/"amend"
        rr=load(parent/"run.py","parent_run");q=load(des/"source/qualify_cpu.py","q_media2");load(am/"media_extract_v13.py","q_amend2").install(q,am)
        proof={(x["speaker"],x["query"]):x for x in json.loads((parent/"qualification/media_manifest.json").read_text())}
        root=sorted({x.parent for x in input_root.rglob("source_manifest.csv") if (x.parent/"raw_av/full").is_dir()})[0]
        rr.prepare_train(q,root,work,out,des,proof)
        want={x["speaker"]:x for x in json.loads((P/"r713_training_media_manifest.json").read_text())};got={x["speaker"]:x for x in json.loads((out/"training_media_manifest.json").read_text())}
        norm=lambda t:[re.sub(r"/kaggle/temp/[^/]+/","",l) for l in t.splitlines() if l.startswith("COMMAND") and "training_media" in l]
        C["support_reference_and_audio_identical_to_r713"]=all(got[s][k]==want[s][k] for s in want for k in ("reference_sha256","support_audio_sha256"))
        C["support_commands_identical_to_r713"]=norm((out/"media_preparation.log").read_text())==(P/"r713_training_media_commands.txt").read_text().splitlines()
        def fm(pth):
            t=subprocess.check_output(["ffmpeg","-nostdin","-v","error","-i",str(pth),"-map","0:v:0","-an","-f","framemd5","-"],text=True,timeout=900)
            return hashlib.sha256("".join(l.rsplit(",",1)[1].strip() for l in t.splitlines() if l and not l.startswith("#")).encode()).hexdigest()
        C["support_decoded_frames_identical_to_r13aq"]=all(fm(work/"training_media"/s/"support.mkv")==p["support_decoded_frames_sha256"][s] for s in want)
        assert C["support_reference_and_audio_identical_to_r713"] and C["support_commands_identical_to_r713"] and C["support_decoded_frames_identical_to_r13aq"]
        print("Inputs and support media verified (bytes, commands, decoded frames).",flush=True)
        s=r8.setup_latentsync(p["r8b"],work,out,env);C["commit_matches_r8b"]=s["head"]==p["latentsync_commit"];C["weights_match_r8b"]=s["weights"]==p["latentsync_weights"]
        assert C["commit_matches_r8b"] and C["weights_match_r8b"] and s["unet_config"]=="configs/unet/stage2.yaml"
        repo=Path(s["repo"]);e0=dict(env,CUDA_VISIBLE_DEVICES="0",R13_PKG=str(P))
        # Pre-fetch shared downloads once (VAE, face detector) so parallel workers never race; record hashes.
        cmd([s["py"],"-c","from diffusers import AutoencoderKL;AutoencoderKL.from_pretrained('stabilityai/sd-vae-ft-mse');from latentsync.utils.face_detector import FaceDetector;FaceDetector('cuda')"],out/"prefetch.log",e0,cwd=repo,timeout=1800)
        aux={str(f.relative_to(repo)):sha(f) for f in (repo/"checkpoints/auxiliary").rglob("*") if f.is_file()};save(out/"auxiliary_weights.json",aux)
        # Zero-adapter merge must leave the U-Net bit-identical (amendment 2).
        zr=out/"zero_merge_check.json";cmd([s["py"],P/"ls_infer_merged.py",s["unet_config"]],out/"zero_merge_check.log",dict(e0,R13_ADAPTER="check_zero",R13_MERGE_REPORT=str(zr)),cwd=repo,timeout=1800)
        C["zero_merge_bit_identical"]=json.loads(zr.read_text())["identical"];assert C["zero_merge_bit_identical"]
        print("Zero-adapter merge leaves the U-Net bit-identical.",flush=True)
        c=p["r8b"]["comparators"]["latentsync15"]
        spk=sorted(want);split={g:spk[g*4:(g+1)*4] if len(gpus)==2 else spk for g in gpus};(out/"renders").mkdir(exist_ok=True)
        def lane(g):
            # Own working dir per GPU: symlinks to the repo, private 'temp' folders.
            wd=work/f"lane{g}";wd.mkdir()
            for x in repo.iterdir():
                if x.name!="temp":(wd/x.name).symlink_to(x)
            e=dict(env,CUDA_VISIBLE_DEVICES=str(g),R13_PKG=str(P))
            for seed in seeds:
                for sp in split[g]:
                    tm=work/"training_media"/sp;ad=private/"adapters"/f"{sp}_seed{seed}.pt";ad.parent.mkdir(parents=True,exist_ok=True);tj=out/"training"/f"{sp}_seed{seed}.json";tj.parent.mkdir(exist_ok=True)
                    ref=inputs/sp/[t for t in tasks if t["speaker"]==sp][0]["query"]/"static.mp4"
                    t0=time.monotonic();rec=dict(speaker=sp,seed=seed,gpu=g)
                    try:
                        cmd([s["py"],P/"ls_train.py","--pkg",P,"--support_video",tm/"support.mkv","--support_audio",tm/"support.wav","--ref",ref,"--seed",str(seed),"--updates",str(p["training"]["updates"]),
                             "--out",tj,"--save_adapter",ad],out/"training"/f"{sp}_seed{seed}.log",e,cwd=wd,timeout=7200)
                        T=json.loads(tj.read_text());rec.update(ok=T["trainable_parameters"]==64000 and T["frozen_params_with_grad"]==0 and T["frozen_base_unchanged"],adapter_sha256=T.get("adapter_sha256"),seconds=time.monotonic()-t0)
                    except Exception as ex:rec.update(ok=False,error=repr(ex),seconds=time.monotonic()-t0)
                    trains.append(rec);save(out/"training_manifest.json",trains);print("trained",sp,"seed",seed,"gpu",g,"ok" if rec["ok"] else rec.get("error"),round(rec["seconds"]),"s",flush=True)
                    if not rec["ok"]:continue
                    for t in [t for t in tasks if t["speaker"]==sp]:
                        qu=t["query"];d=inputs/sp/qu;raw=work/"results"/f"seed{seed}"/sp/qu/"out.mp4";raw.parent.mkdir(parents=True,exist_ok=True)
                        arm=f"latentsync15_lora{seed}";r=dict(model=arm,seed=seed,speaker=sp,query=qu,gpu=g,reference_sha256=sha(d/"ref.png"),audio_sha256=sha(d/"aligned.wav"),adapter_sha256=rec["adapter_sha256"],valid=False);t1=time.monotonic()
                        mr=out/"merge"/f"{sp}_{qu}_seed{seed}.json";mr.parent.mkdir(exist_ok=True)
                        try:
                            cmd([s["py"],P/"ls_infer_merged.py","--unet_config_path",s["unet_config"],"--inference_ckpt_path","checkpoints/latentsync_unet.pt","--inference_steps",str(c["inference_steps"]),
                                 "--guidance_scale",str(c["guidance_scale"]),"--seed",str(p["r8b"]["seed"]),"--video_path",d/"static.mp4","--audio_path",d/"aligned.wav","--video_out_path",raw],
                                out/"renders"/f"{arm}_{sp}_{qu}.log",dict(e,R13_ADAPTER=str(ad),R13_MERGE_REPORT=str(mr)),cwd=wd,timeout=2400)
                            r.update(probe(raw));tg=private/"renders"/sp/qu/f"{arm}.mp4";tg.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(raw,tg);raw.unlink()
                            r.update(relative_path=tg.relative_to(private).as_posix(),sha256=sha(tg),weights_changed=sum(v["changed"] for v in json.loads(mr.read_text())["merge"].values()))
                            g8=p["r8b"]["native_frames_accepted"];r["valid"]=g8[0]<=r["frames"]<=g8[1] and r["avg_fps"]=="25/1" and r["width"]==512 and r["height"]==512
                            if not r["valid"]:r["error"]="frame count, rate or size outside the R8-B gate; retained; no repair"
                        except Exception as ex:r["error"]=repr(ex)
                        r["seconds"]=time.monotonic()-t1;records.append(r);save(out/"render_manifest.json",records)
                        print(arm,sp,qu,"PASS" if r["valid"] else r.get("error"),round(r["seconds"]),"s",flush=True)
        with ThreadPoolExecutor(len(gpus)) as ex:list(ex.map(lane,gpus))
        planned=20*len(seeds);st.update(trained=sum(r["ok"] for r in trains),planned_renders=planned,valid_renders=sum(r["valid"] for r in records))
        st["status"]="generation_complete" if st["trained"]==8*len(seeds) and st["valid_renders"]==planned else "generation_partial"
    except Exception as e:
        st.update(error=repr(e),traceback=traceback.format_exc());print(st["traceback"],flush=True)
    finally:
        save(out/"render_manifest.json",records);save(out/"training_manifest.json",trains)
        if any("relative_path" in r for r in records) or (private/"adapters").exists():
            save(private/"render_manifest.json",records);save(private/"training_manifest.json",trains);save(private/"provenance.json",st)
            pp=output_root/(name+"_PRIVATE_MEDIA.bin");st["private_archive_sha256"]=archive(private,pp,zipfile.ZIP_STORED);st["private_archive_name"]=pp.name
        save(out/"status.json",st);zp=output_root/(name+("_FINAL.zip" if st["status"]=="generation_complete" else "_BLOCKED.zip" if st["status"]=="blocked" else "_PROGRESS.zip"))
        print(json.dumps(st,indent=2),flush=True);print("Verified metadata archive:",zp,"SHA-256:",archive(out,zp),flush=True)
