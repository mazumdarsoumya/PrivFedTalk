"""CPU scoring adapter, locked before generation. Query pixels never feed generator."""
import sys,os,json,ast,math,traceback,subprocess,hashlib
from pathlib import Path
import numpy as np,cv2,torch
from mmpose.apis import init_model,inference_topdown
from mmpose.structures import merge_data_samples
from skimage.metrics import structural_similarity
package,work,out,repo,private=map(Path,sys.argv[1:6]);out.mkdir(parents=True,exist_ok=True);sys.path.insert(0,str(package/'source'))
import metric_definitions as md
import sface_helpers as sf
assert not torch.cuda.is_available();cv2.setNumThreads(2);torch.set_num_threads(4)
pose_model=init_model(str(repo/'musetalk/utils/dwpose/rtmpose-l_8xb32-270e_coco-ubody-wholebody-384x288.py'),str(repo/'models/dwpose/dw-ll_ucoco_384.pth'),device='cpu').eval().float()
IDX=np.array([27,28,29,36,39,42,45]);historical=package/'historical_r7/source/r723_extension.py'
needed={'landmarks','similarity','full_landmarks','align_target','metric','geom_error'};nodes=[n for n in ast.parse(historical.read_text()).body if isinstance(n,ast.FunctionDef) and n.name in needed];assert {n.name for n in nodes}==needed
exec(compile(ast.Module(body=nodes,type_ignores=[]),str(historical),'exec'),globals())
sf.det=cv2.FaceDetectorYN.create(str(work/'yunet.onnx'),'',(512,512),.7,.3,5000)
sf.rec=cv2.FaceRecognizerSF.create(str(work/'sface.onnx'),'');sf.selection_records=[]
labels=['frozen','lora42','sadtalker'];samples=list(range(8,199,10));assert len(samples)==20

def save(n,x): (out/n).write_text(json.dumps(x,indent=2,allow_nan=False)+'\n')
def frames(p):
    cap=cv2.VideoCapture(str(p));j=0
    try:
        while True:
            ok,f=cap.read()
            if not ok:break
            assert f.shape==(512,512,3);yield j,f;j+=1
    finally:cap.release()
    assert j==200,(str(p),j)
def mean(x):return float(np.mean(x)) if x else None
def pose_proxy(p,ref):
    # 2-D image-plane motion, not Euler angles or 3-D pose.
    a,b=p[[3,6]]; ra,rb=ref[[3,6]]
    e=float(np.linalg.norm(rb-ra)); assert e>1
    d=(p.mean(0)-ref.mean(0))/e
    roll=float(np.arctan2(*(b-a)[::-1])-np.arctan2(*(rb-ra)[::-1]))
    return [float(d[0]),float(d[1]),float(np.linalg.norm(b-a)/e),float(np.arctan2(np.sin(roll),np.cos(roll)))]
rows=[];framemetrics=[];errors=[];motion=[]
geo=json.loads((private/'reference_geometry.json').read_text()); boxby={r['speaker']:r for r in geo}
for t in json.loads((package/'tasks.json').read_text()):
    sp,q=t['speaker'],t['query'];d=work/'av_clips'/sp/q;ref=cv2.imread(str(d/'ref.png'));assert ref is not None
    assert hashlib.sha256((d/'ref.png').read_bytes()).hexdigest()==boxby[sp]['reference_sha256'];box=tuple(boxby[sp]['box']);x1,y1,x2,y2=box;refpts=landmarks(ref)
    # Real raw pixels and aligned geometry cached only in memory for this query.
    targets={}; real_features={}
    for j,f in frames(d/'real_control.mkv'):
        if j in samples:real_features[j]=sf.feature(f,dict(speaker=sp,query=q,arm='real_control',frame=j))[0]
        try: motion.append(dict(speaker=sp,query=q,arm='real_control',frame=j,pose=pose_proxy(landmarks(f),refpts)))
        except Exception as e:errors.append(dict(speaker=sp,query=q,arm='real_control',frame=j,metric='native_motion',error=repr(e)))
        try:
            w,valid=align_target(f,ref,refpts,box);pts=full_landmarks(w);targets[j]=(w,valid,pts)
        except Exception as e:errors.append(dict(speaker=sp,query=q,arm='real_control',frame=j,error=repr(e)))
    enrollment=sf.feature(ref,dict(speaker=sp,query=q,arm='enrollment',frame=25))[0]; features={}; qr={}
    for label in labels:
        features[label]={};recs=[];g_lips=[];r_lips=[];gp=[];rp=[]
        for j,gen in frames(private/'renders'/sp/q/(label+'.mkv')):
            if j in samples:features[label][j]=sf.feature(gen,dict(speaker=sp,query=q,arm=label,frame=j))[0]
            r=dict(speaker=sp,query=q,arm=label,frame=j,nmle=None)
            try:
                native_pts=full_landmarks(gen);motion.append(dict(speaker=sp,query=q,arm=label,frame=j,pose=pose_proxy(native_pts[IDX],refpts)))
            except Exception as e:errors.append(dict(speaker=sp,query=q,arm=label,frame=j,metric='native_motion',error=repr(e)))
            if j in targets:
                real,valid,pts=targets[j]
                try:
                    gpts=full_landmarks(gen);r['nmle']=geom_error(gpts,pts);gl,rl,gp1,rp1=md.lip_motion(gpts,pts);g_lips.append(gl);r_lips.append(rl);gp.append(gp1);rp.append(rp1)
                except Exception as e:errors.append(dict(speaker=sp,query=q,arm=label,frame=j,error=repr(e)))
                try:
                    m=pts[48:68];pad=max(8,int(np.ptp(m[:,0])*.20));xa=max(x1,int(m[:,0].min())-pad);xb=min(x2,int(m[:,0].max())+pad+1);ya=max(y1,int(m[:,1].min())-pad);yb=min(y2,int(m[:,1].max())+pad+1)
                    face=metric(gen[y1:y2,x1:x2],real[y1:y2,x1:x2]);r.update({'face_'+n:v for n,v in face.items()});assert xb-xa>=11 and yb-ya>=11 and valid[ya:yb,xa:xb].all();mouth=metric(gen[ya:yb,xa:xb],real[ya:yb,xa:xb]);r.update({'mouth_'+n:v for n,v in mouth.items()})
                except Exception as e:errors.append(dict(speaker=sp,query=q,arm=label,frame=j,metric='pixel',error=repr(e)))
                try:
                    ag,gv=align_target(gen,ref,refpts,box)
                    assert (valid[y1:y2,x1:x2].astype(bool)&gv[y1:y2,x1:x2].astype(bool)).mean()>=.98
                    am=metric(ag[y1:y2,x1:x2],real[y1:y2,x1:x2]);r.update({'both_aligned_face_'+n:v for n,v in am.items()})
                except Exception as e:errors.append(dict(speaker=sp,query=q,arm=label,frame=j,metric='both_aligned_face',error=repr(e)))
            recs.append(r);framemetrics.append(r)
        arm=label;seed=42 if label=='lora42' else None; validn=sum(r['nmle'] is not None for r in recs)
        row=dict(speaker=sp,query=q,arm=arm,seed=seed,nmle_valid_frames=validn,nmle=mean([r['nmle'] for r in recs]) if validn==200 else None)
        for roi in ('face','mouth'):
            complete=all(roi+'_ssim' in r for r in recs);row[roi+'_valid_frames']=sum(roi+'_ssim' in r for r in recs);row[roi+'_identical_frames']=sum(bool(r.get(roi+'_identical')) for r in recs)
            row[roi+'_ssim']=mean([r[roi+'_ssim'] for r in recs]) if complete else None;row[roi+'_psnr_db']=mean([r[roi+'_psnr_db'] for r in recs if r[roi+'_psnr_db'] is not None]) if complete else None
        if len(g_lips)==len(r_lips)==len(gp)==len(rp)==200:
            row.update(lip_corr=md.corr(np.array(g_lips)[:,0],np.array(r_lips)[:,0]),lip_corr_inner=md.corr(np.array(g_lips)[:,1],np.array(r_lips)[:,1]),temporal_jitter=md.jitter(gp),temporal_jitter_error=md.jitter_error(gp,rp))
        else:row.update(lip_corr=None,lip_corr_inner=None,temporal_jitter=None,temporal_jitter_error=None)
        complete=all('both_aligned_face_ssim' in r for r in recs)
        row['both_aligned_face_valid_frames']=sum('both_aligned_face_ssim' in r for r in recs)
        row['both_aligned_face_ssim']=mean([r['both_aligned_face_ssim'] for r in recs]) if complete else None
        row['both_aligned_face_psnr_db']=mean([r['both_aligned_face_psnr_db'] for r in recs if r['both_aligned_face_psnr_db'] is not None]) if complete else None
        qr[label]=row
    common=[j for j in samples if real_features.get(j) is not None and all(features[a].get(j) is not None for a in labels)] if enrollment is not None else []
    for label,row in qr.items():
        row['sface_common_frames']=len(common);row['sface_enrollment']=mean([sf.cos(features[label][j],enrollment) for j in common]) if len(common)>=18 else None;row['sface_query']=mean([sf.cos(features[label][j],real_features[j]) for j in common]) if len(common)>=18 else None;rows.append(row)
    save('query_geometry_identity.json',rows);save('frame_metrics.json',framemetrics);save('geometry_failures.json',errors);save('sface_selection.json',sf.selection_records);save('native_motion_frames.json',motion);print('Scored',sp,q,flush=True)
