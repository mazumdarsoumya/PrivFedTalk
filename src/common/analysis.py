"""Prospective R7.13 statistical analysis. Input is one row per speaker/query/arm/seed.
Frozen seed is null. All metrics are query aggregates on locked frame support.
No inference from partial cohorts. Cross-session is secondary only.
"""
import itertools, json, math, sys
import numpy as np
from scipy.stats import t, nct, chi2
SEEDS=(42,123,2026)
SPEAKERS=tuple(f'HDTF_CAL_{i:03d}' for i in range(1,9))
ALT={SPEAKERS[i-1] for i in (2,4,6,7)}
METRICS=('nmle','face_psnr_db','face_ssim','mouth_psnr_db','mouth_ssim','lip_corr','lip_corr_inner','temporal_jitter','temporal_jitter_error','sync_confidence','sync_margin','sface_enrollment','sface_query')
def numeric(v): return isinstance(v,(int,float)) and not isinstance(v,bool) and math.isfinite(v)
def power(n,sd,delta=.002):
    if sd==0:return 1.0
    c=t.ppf(.975,n-1); nc=delta*math.sqrt(n)/sd
    return float(nct.sf(c,n-1,nc)+nct.cdf(-c,n-1,nc))
def required_n(sd):
    if sd<=0:return None # zero observed variance is not a credible planning estimate
    lo,hi=2,2
    while hi<1000000 and power(hi,sd)<.9:hi*=2
    if power(hi,sd)<.9:return None
    while lo<hi:
        m=(lo+hi)//2
        if power(m,sd)>=.9:hi=m
        else:lo=m+1
    return lo
def inference(d):
    d=np.asarray(d,float); assert d.shape==(8,) and np.isfinite(d).all()
    m=float(d.mean()); sd=float(d.std(ddof=1)); rad=float(t.ppf(.975,7)*sd/math.sqrt(8))
    perm=np.array(list(itertools.product((-1,1),repeat=8)))@d/8
    p=float(np.mean(np.abs(perm)>=abs(m)-1e-15))
    lo=sd*math.sqrt(7/chi2.ppf(.975,7));hi=sd*math.sqrt(7/chi2.ppf(.025,7))
    return dict(mean=m,sd=sd,ci95=[m-rad,m+rad],sign_flip_p=p,assignments=256,sd_ci95=[lo,hi],required_n=required_n(sd),required_n_sd_upper=required_n(hi),power_at_30=power(30,sd) if sd>0 else None,delta=.002)
def analyze(rows,qualification):
    lookup={}
    for r in rows:
        k=(r['speaker'],r['query'],r['arm'],r.get('seed'))
        assert k not in lookup,('duplicate',k)
        sp,q,a,s=k; assert sp in SPEAKERS and (q in ('query1','query2') or q=='cross' and sp in ALT)
        assert (a=='frozen' and s is None) or (a=='lora' and s in SEEDS)
        lookup[k]=r
    def contrast(sp,qs,metric):
        values=[]
        for q in qs:
            f=lookup.get((sp,q,'frozen',None),{})
            for s in SEEDS:
                r=lookup.get((sp,q,'lora',s),{})
                if not numeric(f.get(metric)) or not numeric(r.get(metric)):return None
                if metric=='nmle' and (f.get('nmle_valid_frames')!=200 or r.get('nmle_valid_frames')!=200):return None
                values.append(r[metric]-f[metric])
        return float(np.mean(values))
    by={sp:{m:contrast(sp,('query1','query2'),m) for m in METRICS} for sp in SPEAKERS}
    cross={sp:{m:contrast(sp,('cross',),m) for m in METRICS} for sp in sorted(ALT)}
    primary=[by[sp]['nmle'] for sp in SPEAKERS]
    qs={(r['speaker'],r['query']):bool(r['passed']) for r in qualification}
    qualified=[sp for sp in SPEAKERS if all(qs.get((sp,q),False) for q in ('query1','query2'))]
    sm=[by[sp]['sync_margin'] for sp in SPEAKERS]; sf=[by[sp]['sface_query'] for sp in SPEAKERS]
    sync_pass=None if len(qualified)!=8 or any(v is None for v in sm) else bool(np.mean(sm)>=-.25 and min(sm)>=-.50)
    sface_pass=None if any(v is None for v in sf) else bool(np.mean(sf)>=-.01)
    summary={m:dict(n=sum(by[s][m] is not None for s in SPEAKERS),mean=float(np.mean([by[s][m] for s in SPEAKERS if by[s][m] is not None])) if any(by[s][m] is not None for s in SPEAKERS) else None) for m in METRICS}
    return dict(calibration_only=True,confirmatory=False,scientific_go=False,speaker_changes=by,cross_session_changes=cross,secondary_descriptive=summary,primary=inference(primary) if all(v is not None for v in primary) else None,primary_missing_speakers=[s for s in SPEAKERS if by[s]['nmle'] is None],sync_qualified=qualified,sync_unqualified=[s for s in SPEAKERS if s not in qualified],sync_guardrail=sync_pass,sface_guardrail=sface_pass)
if __name__=='__main__':
    from pathlib import Path
    p=Path(sys.argv[1]);q=Path(sys.argv[2]);out=Path(sys.argv[3]);out.write_text(json.dumps(analyze(json.loads(p.read_text()),json.loads(q.read_text())),indent=2,allow_nan=False))
