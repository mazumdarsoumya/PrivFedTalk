
import sys, os, json, subprocess, traceback, pickle, csv, wave
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import torch
from SyncNetInstance import SyncNetInstance
WORK,OUT,REPO=map(Path,sys.argv[1:4])
VSHIFT=15; assert not torch.cuda.is_available(); torch.set_num_threads(4)
model=SyncNetInstance(device="cpu")
model.loadParameters(str(REPO/"data/syncnet_v2.model"))
model.eval()
def run(args,log):
    with log.open("w") as f: subprocess.run(list(map(str,args)),check=True,stdout=f,stderr=subprocess.STDOUT,timeout=900)
def probe(p):
    return json.loads(subprocess.check_output(["ffprobe","-v","error","-select_streams","v:0","-count_packets","-show_entries","stream=nb_read_packets,r_frame_rate,width,height","-of","json",str(p)]))["streams"][0]
def wav_data(p):
    with wave.open(str(p),"rb") as w:
        assert (w.getnchannels(),w.getsampwidth(),w.getframerate(),w.getnframes())==(1,2,16000,128000), str(p)
        return w.readframes(w.getnframes())
rows=[]; failures=[]
def flush():
    (OUT/"scores.json").write_text(json.dumps(rows,indent=2,allow_nan=False))
    (OUT/"failures.json").write_text(json.dumps(failures,indent=2))
for task in json.loads((WORK/"tasks.json").read_text()):
  speaker=task["speaker"]
  for query in (task["query"],):
    src=WORK/"av_clips"/speaker/query
    for arm in task.get("arms", ["real_control","static_reference"]):
      key=f"{speaker}_{query}_{arm}"
      print("Tracking",key,flush=True)
      local=WORK/"tracking"/key; local.mkdir(parents=True,exist_ok=True)
      try:
        merged=local/"aligned.mkv"
        run(["ffmpeg","-y","-v","error","-i",src/(arm+".mkv"),"-i",src/"aligned.wav","-map","0:v:0","-map","1:a:0","-c:v","copy","-c:a","pcm_s16le",merged],OUT/(key+"_mux.log"))
        run([sys.executable,REPO/"r781_pipeline.py","--videofile",merged,"--reference",key,"--data_dir",local,"--facedet_scale","0.5","--min_face_size","64"],OUT/(key+"_tracking.log"))
        avi=local/"pyavi"/key/"video.avi"
        frames=sorted((local/"pyframes"/key).glob("*.jpg"))
        converted=probe(avi)
        with (local/"pywork"/key/"faces.pckl").open("rb") as f: detections=pickle.load(f)
        sizes=[max(float(x["bbox"][2]-x["bbox"][0]),float(x["bbox"][3]-x["bbox"][1])) for frame in detections for x in frame]
        info=dict(decoded_jpegs=len(frames),video_probe=converted,detected_frames=sum(bool(x) for x in detections),
                  multiple_detection_frames=sum(len(x)>1 for x in detections),
                  detection_size_min=min(sizes) if sizes else None,
                  detection_size_mean=float(np.mean(sizes)) if sizes else None,
                  detection_size_max=max(sizes) if sizes else None)
        (OUT/(key+"_tracking_diagnostic.json")).write_text(json.dumps(info,indent=2))
        assert len(frames)==200 and int(converted["nb_read_packets"])==200 and converted["r_frame_rate"]=="25/1",info
        assert wav_data(local/"pyavi"/key/"audio.wav")==wav_data(src/"aligned.wav"), "converted audio mismatch"
        # This pickle is produced locally by the pinned official tracking code, not by user data.
        with (local/"pywork"/key/"tracks.pckl").open("rb") as f: tracks=pickle.load(f)
        # No best-track cherry-picking. Full-length, unique face track required.
        assert len(tracks)==1, f"expected 1 face track, got {len(tracks)}"
        fr=np.asarray(tracks[0]["track"]["frame"])
        assert np.array_equal(fr,np.arange(200)), f"incomplete face track {fr[:1]}..{fr[-1:]} ({len(fr)})"
        crop=local/"pycrop"/key/"00000.avi"
        s=probe(crop); assert (int(s["nb_read_packets"]),s["r_frame_rate"],s["width"],s["height"])==(200,"25/1",224,224)
        for variant,lag in ((("aligned",0),) if arm=="static_reference" else (("aligned",0),("source_minus8",-8),("source_plus8",8))):
          clip=local/(variant+"_crop.avi")
          run(["ffmpeg","-y","-v","error","-i",crop,"-i",src/(variant+".wav"),"-map","0:v:0","-map","1:a:0","-c:v","copy","-c:a","pcm_s16le",clip],OUT/(key+"_"+variant+"_mux.log"))
          opt=SimpleNamespace(tmp_dir=str(local/"sync_tmp"),reference=variant,batch_size=20,vshift=VSHIFT)
          with torch.inference_mode(): offset,conf,dist=model.evaluate(opt,str(clip))
          extracted=local/"sync_tmp"/variant
          assert len(list(extracted.glob("*.jpg")))==200, "evaluator extraction frame count mismatch"
          assert wav_data(extracted/"audio.wav")==wav_data(src/(variant+".wav")), "evaluator audio extraction mismatch"
          d=np.asarray(dist,dtype=np.float64)
          assert d.shape==(195,2*VSHIFT+1) and np.isfinite(d).all(),d.shape
          curve=d.mean(axis=0)
          # Keep original padded-distance statistics plus a separate equal-interior score.
          interior=d[VSHIFT:-VSHIFT].mean(axis=0)
          np.savez_compressed(OUT/(key+"_"+variant+"_distances.npz"),distances=d,mean_curve=curve,interior_curve=interior)
          rows.append(dict(speaker=speaker,query=query,arm=arm,audio=variant,source_lag_frames=lag,
            offset=int(offset),confidence=float(conf),min_distance=float(curve.min()),
            zero_distance=float(curve[VSHIFT]),interior_zero_distance=float(interior[VSHIFT]),
            interior_min_distance=float(interior.min()),frames=200,windows=len(d)))
          flush()
        # Reclaim scratch video; retain numeric curves and tracking log.
        import shutil
        shutil.rmtree(local)
      except Exception as e:
        failures.append(dict(speaker=speaker,query=query,arm=arm,error=repr(e),traceback=traceback.format_exc()))
        flush()
flush()
