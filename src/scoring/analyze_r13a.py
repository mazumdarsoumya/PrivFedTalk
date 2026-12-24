"""R13-A merge: replay of frozen LatentSync 1.5 against the archived R8-B-SCORE rows (per-frame geometry, query-level geometry
except SFace, which depends on the common frames of the arms scored together, and SyncNet per track), then paired
contrasts LatentSync+adapter minus frozen LatentSync. Calibration only: 8 reused speakers; descriptive."""
import sys,json,itertools
from pathlib import Path
import numpy as np
from scipy import stats
pkg,out,r8b,N,LA=Path(sys.argv[1]),Path(sys.argv[2]),Path(sys.argv[3]),int(sys.argv[4]),sys.argv[5]
sys.path.insert(0,str(pkg/'source'));from metric_definitions import fixed_lag_margin
ARMS=['latentsync15',LA]
rows=json.loads((out/'query_geometry_identity.json').read_text());sync=json.loads((out/'sync/scores.json').read_text())
look={(r['speaker'],r['query'],r['arm']):r for r in rows};assert len(look)==len(rows)
sr={(x['speaker'],x['query'],x['arm'],x['audio']):x for x in sync}
dist=lambda d,k:np.load(d/'sync'/('_'.join(k)+'_distances.npz'),allow_pickle=False)['distances']
for k,r in look.items():
    keys=[(*k,a) for a in ('aligned','source_minus8','source_plus8')]
    if all(x in sr for x in keys):r.update(sync_confidence=sr[keys[0]]['confidence'],sync_offset=sr[keys[0]]['offset'],sync_margin=fixed_lag_margin(*(dist(out,x) for x in keys)))
    else:r.update(sync_confidence=None,sync_offset=None,sync_margin=None)
checked=0;fails=[]
def cmp(a,b,key,f,tol=1e-5):
    global checked
    if a is None and b is None:return
    checked+=1
    if a is None or b is None or not np.isfinite(a) or not np.isfinite(b) or abs(a-b)>tol:fails.append(dict(key=key,metric=f,new=a,archived=b))
old_fm={(x['speaker'],x['query'],x['arm'],x['frame']):x for x in json.loads((r8b/'frame_metrics.json').read_text()) if x['arm']=='latentsync15'}
ff=['nmle','face_mse','mouth_mse','both_aligned_face_mse','face_psnr_db','face_ssim','mouth_psnr_db','mouth_ssim','both_aligned_face_psnr_db','both_aligned_face_ssim']
for x in json.loads((out/'frame_metrics.json').read_text()):
    if x['arm']!='latentsync15':continue
    o=old_fm.get((x['speaker'],x['query'],x['arm'],x['frame']))
    if o is None:fails.append(dict(key=[x['speaker'],x['query'],x['frame']],error='missing archived frame'));continue
    for f in ff:cmp(x.get(f),o.get(f),[x['speaker'],x['query'],x['frame']],f)
old_q={(x['speaker'],x['query']):x for x in json.loads((r8b/'query_metrics.json').read_text()) if x['arm']=='latentsync15'}
qf=['nmle','face_psnr_db','face_ssim','mouth_psnr_db','mouth_ssim','lip_corr','lip_corr_inner','temporal_jitter_error','both_aligned_face_psnr_db','sync_confidence','sync_offset','sync_margin']
for (s,k,a),r in look.items():
    if a=='latentsync15':
        for f in qf:cmp(r.get(f),old_q[(s,k)].get(f),[s,k],f,1e-6)
metrics=['nmle','mouth_psnr_db','mouth_ssim','face_psnr_db','face_ssim','both_aligned_face_psnr_db','lip_corr','lip_corr_inner','temporal_jitter_error','sface_enrollment','sface_query','sync_confidence','sync_margin']
def signflip(d):
    d=np.asarray(d);o=abs(d.mean());return float(np.mean([abs((d*np.array(s)).mean())>=o-1e-15 for s in itertools.product([1,-1],repeat=len(d))]))
summary={}
for cohort,qs in (('primary',['query1','query2']),('cross',['cross'])):
    sps=sorted({k[0] for k in look if all((k[0],q,a) in look for q in qs for a in ARMS)});summary[cohort]={}
    for m in metrics:
        per={}
        for s in sps:
            v={a:[look[(s,q,a)].get(m) for q in qs] for a in ARMS}
            if all(x is not None and np.isfinite(x) for vv in v.values() for x in vv):per[s]={a:float(np.mean(vv)) for a,vv in v.items()}
        res=dict(complete_speakers=len(per),means={a:(float(np.mean([p[a] for p in per.values()])) if per else None) for a in ARMS},per_speaker=per)
        if len(per)>=3:
            d=np.array([p[LA]-p['latentsync15'] for p in per.values()]);n=len(d);se=d.std(ddof=1)/np.sqrt(n);t=stats.t.ppf(.975,n-1)
            res['contrast']=dict(name=LA+'_minus_latentsync15',n=n,mean=float(d.mean()),ci95=[float(d.mean()-t*se),float(d.mean()+t*se)],signflip_p=signflip(d),n_positive=int((d>0).sum()))
        summary[cohort][m]=res
an=dict(stage='R13-A-SCORE',window_frames=N,arm=LA,replay_passed=len(fails)==0 and checked>0,replay_checked_values=checked,replay_failures=fails[:200],summary=summary,
        note='Calibration cohort reused from R7.13-R10-B and R8-B; descriptive; no multiplicity adjustment; SFace is not replayed because its common frames depend on the arms scored together',scientific_go=False,confirmatory=False,federation=False)
(out/'analysis.json').write_text(json.dumps(an,indent=2,allow_nan=False)+'\n');(out/'query_metrics.json').write_text(json.dumps(list(look.values()),indent=2,allow_nan=False)+'\n')
print('replay',an['replay_passed'],checked,len(fails))
