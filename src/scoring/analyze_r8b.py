"""R8-B merge: per-speaker summaries, paired contrasts (LoRA minus each arm), replay of per-frame geometry
against archived R8-A frames 0..N-1. Calibration only: 8 reused speakers; no claim, no promotion."""
import sys,json,itertools
from pathlib import Path
import numpy as np
from scipy import stats
pkg,out,r8a,N=Path(sys.argv[1]),Path(sys.argv[2]),Path(sys.argv[3]),int(sys.argv[4])
sys.path.insert(0,str(pkg/'source'));from metric_definitions import fixed_lag_margin
ARMS=['frozen','lora42','sadtalker','latentsync15','wav2lip']
rows=json.loads((out/'query_geometry_identity.json').read_text());sync=json.loads((out/'sync/scores.json').read_text())
look={(r['speaker'],r['query'],r['arm']):r for r in rows};assert len(look)==len(rows)
sr={(x['speaker'],x['query'],x['arm'],x['audio']):x for x in sync}
dist=lambda k:np.load(out/'sync'/('_'.join(k)+'_distances.npz'),allow_pickle=False)['distances']
for k,r in look.items():
    keys=[(*k,a) for a in ('aligned','source_minus8','source_plus8')]
    if all(x in sr for x in keys):r.update(sync_confidence=sr[keys[0]]['confidence'],sync_offset=sr[keys[0]]['offset'],sync_margin=fixed_lag_margin(*(dist(x) for x in keys)))
    else:r.update(sync_confidence=None,sync_offset=None,sync_margin=None)
# Replay: identical per-frame metrics on frames 0..N-1 for arms already scored by R8-A.
fm_new=json.loads((out/'frame_metrics.json').read_text());old_path=next(r8a.rglob('frame_metrics.json'));fm_old=json.loads(old_path.read_text())
ix={(x['speaker'],x['query'],x['arm'],x['frame']):x for x in fm_old}
fields=['nmle','face_mse','mouth_mse','both_aligned_face_mse','face_psnr_db','face_ssim','mouth_psnr_db','mouth_ssim','both_aligned_face_psnr_db','both_aligned_face_ssim']
checked=0;fails=[]
for x in fm_new:
    if x['arm'] in ('frozen','lora42','sadtalker'):
        o=ix.get((x['speaker'],x['query'],x['arm'],x['frame']))
        if o is None:fails.append(dict(key=[x['speaker'],x['query'],x['arm'],x['frame']],error='missing archived frame'));continue
        for f in fields:
            a,b=x.get(f),o.get(f)
            if a is None and b is None:continue
            checked+=1
            if a is None or b is None or not np.isfinite(a) or not np.isfinite(b) or abs(a-b)>1e-5:fails.append(dict(key=[x['speaker'],x['query'],x['arm'],x['frame']],metric=f,new=a,archived=b))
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
        res=dict(complete_speakers=len(per),eligible_speakers=len(sps),means={a:(float(np.mean([p[a] for p in per.values()])) if per else None) for a in ARMS},contrasts={})
        for b in ARMS:
            if b=='lora42' or len(per)<3:continue
            d=np.array([p['lora42']-p[b] for p in per.values()]);n=len(d);se=d.std(ddof=1)/np.sqrt(n);t=stats.t.ppf(.975,n-1)
            res['contrasts']['lora42_minus_'+b]=dict(n=n,mean=float(d.mean()),ci95=[float(d.mean()-t*se),float(d.mean()+t*se)],signflip_p=signflip(d),n_positive=int((d>0).sum()))
        res['per_speaker']=per;summary[cohort][m]=res
an=dict(stage='R8-B-SCORE',window_frames=N,replay_passed=len(fails)==0 and checked>0,replay_checked_values=checked,replay_failures=fails[:200],summary=summary,
        note='Calibration cohort reused from R7.13/R8-A/R9-B/R10-B; descriptive only; no superiority claim; no multiplicity adjustment',scientific_go=False,confirmatory=False,federation=False)
(out/'analysis.json').write_text(json.dumps(an,indent=2,allow_nan=False)+'\n');(out/'query_metrics.json').write_text(json.dumps(list(look.values()),indent=2,allow_nan=False)+'\n')
print('replay',an['replay_passed'],checked,len(fails))
