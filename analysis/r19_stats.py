"""R19-A verdicts from the shard archives. Rules: R19 parent, R19-A amendment, scoring note."""
import sys,json,zipfile,io,csv
import numpy as np
from scipy import stats
MET=[('M1 mouth PSNR','mouth_psnr_db',1,.20),('M2 calibrated sync','mk',1,.30),('M3 NMLE','nmle',-1,.0010),('M4 SFace','sface_query',1,.005),('M5 jitter error','temporal_jitter_error',-1,.0002)]
SEEDS=['lora42','lora123','lora2026'];COMP=['frozen','latentsync15','wav2lip','sadtalker','videoretalking']
def margin(d):
    a=np.asarray(d,float)[15:-15].mean(0);k=np.arange(-6,7);m=(a[15+k-8]+a[15+k+8])/2-a[15+k];return float(m[6]),float(m.max()),int(k[m.argmax()])
def signflip(d):
    d=np.asarray(d,float);r=np.random.default_rng(19019);o=abs(d.sum());c=0
    for i in range(0,200000,4000):c+=int((np.abs((2*r.integers(0,2,(4000,len(d)),dtype=np.int8)-1)@d)>=o-1e-12*max(1,o)).sum())
    return (c+1)/200001
def holm(p):
    o=np.argsort(p);a=np.empty(len(p));c=0
    for i,j in enumerate(o):c=max(c,min(1,(len(p)-i)*p[j]));a[j]=c
    return a
def load(paths):
    V={}
    for p in paths:
        z=zipfile.ZipFile(p);n={x.split('/',1)[1]:x for x in z.namelist()};assert json.loads(z.read(n['status.json']))['status']=='scoring_complete'
        for r in json.loads(z.read(n['query_geometry_identity.json'])):V[(r['speaker'][-3:],r['arm'])]=dict(r)
        for r in json.loads(z.read(n['sync/scores.json'])):
            d=np.load(io.BytesIO(z.read(n[f"sync/{r['speaker']}_query1_{r['arm']}_aligned_distances.npz"])))['distances']
            m0,mk,k=margin(d);V[(r['speaker'][-3:],r['arm'])].update(m0=m0,mk=mk,lag=k,lse_c=r['confidence'],lse_d=r['min_distance'])
    return V
def ours(V,s,f):
    v=[V.get((s,a),{}).get(f) for a in SEEDS];return None if any(x is None for x in v) else float(np.mean(v))
def verdicts(V):
    out=[]
    for c in COMP:
        R=[]
        for name,f,sg,dl in MET:
            sp=[s for s in sorted({k[0] for k in V}) if (s,c) in V and V[(s,c)].get(f) is not None and ours(V,s,f) is not None]
            d=np.array([sg*(ours(V,s,f)-V[(s,c)][f]) for s in sp]);n=len(d)
            if n<2:R.append(dict(comparator=c,metric=name,n=n,p=1.));continue
            h=stats.t.ppf(.975,n-1)*d.std(ddof=1)/n**.5
            R.append(dict(comparator=c,metric=name,n=n,ours=float(np.mean([ours(V,s,f) for s in sp])),theirs=float(np.mean([V[(s,c)][f] for s in sp])),diff=float(d.mean()),lo=float(d.mean()-h),hi=float(d.mean()+h),wins=int((d>0).sum()),p=signflip(d),delta=dl))
        for r,a in zip(R,holm(np.array([r['p'] for r in R]))):
            r['p_holm']=float(a)
            if r['n']<8:r['verdict']='descriptive'
            elif a<.05 and r['diff']>r['delta']:r['verdict']='superior'
            elif r['lo']>-r['delta'] and r['hi']<r['delta']:r['verdict']='equivalent'
            elif a<.05 and r['diff']<-r['delta']:r['verdict']='inferior'
            else:r['verdict']='inconclusive'
        out+=R
    return out
if __name__=='__main__':
    V=load(sys.argv[2:]);o=verdicts(V);F=['comparator','metric','n','ours','theirs','diff','lo','hi','wins','p','p_holm','delta','verdict']
    with open(sys.argv[1]+'/r19_verdicts.csv','w',newline='') as f:w=csv.DictWriter(f,F);w.writeheader();w.writerows(o)
    json.dump([dict(speaker=k[0],arm=k[1],**{x:v.get(x) for x in ('mouth_psnr_db','mouth_ssim','face_psnr_db','face_ssim','nmle','sface_query','temporal_jitter_error','lip_corr_inner','m0','mk','lag','lse_c','lse_d')}) for k,v in sorted(V.items())],open(sys.argv[1]+'/r19_per_speaker.json','w'),indent=0)
    for r in o:print(r['comparator'],r['metric'],r['n'],*(round(r.get(x,float('nan')),5) for x in ('ours','theirs','diff','lo','hi','p_holm')),r['verdict'])
    for c in COMP:print(c,'superior',sum(r['verdict']=='superior' for r in o if r['comparator']==c),'of 5')
