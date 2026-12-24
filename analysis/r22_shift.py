"""R22 follow-up (exploratory, post hoc): closure score against an applied shift. Uses the saved R20-A aperture series and phoneme times."""
import json,zipfile,os,re
import numpy as np
from scipy import stats
D=os.path.expanduser('~/mnt/Downloads/')
S=json.load(open('r20/sA/r20_series.json'));E=json.load(open(D+'r22_phoneme_events.json'))
z=zipfile.ZipFile(D+'PrivFedTalk_R22_PRIVATE.zip');R={(r['speaker'],str(r['query'])[-1]):r for r in json.loads(z.read('r22_rows.json'))}
BIL={'p','b','m','mʲ','pː','pʲ','ph','bʲ','bː','bʰ','pʰ'};OPEN={'a','aː','æ','æː','ɑ','ɑː','ɑːɹ','aɪ','aʊ','aɪɚ','aɪə'}
LAG=json.loads(open('lags22.json').read());NM=['real_control','frozen','lora42','lora123','lora2026']
def curve(ap,ev,ks,closing=True):
    ap=np.asarray(ap,float);n=len(ap);rk=np.array([(np.sum(ap<v)+.5*np.sum(ap==v))/n for v in ap])
    f=[None]*n
    for t in range(2,n-2):f[t]=(1-rk[t-2:t+3].min()) if closing else rk[t-2:t+3].max()
    ch=np.mean([f[t] for t in range(2,n-2)]);o=[]
    for k in ks:
        T=[int(25*t)-k for t in ev];T=[t for t in T if 2<=t<n-2];o.append(float(np.mean([f[t] for t in T])-ch) if len(T)>=3 else None)
    return o
bad=0;m=0;dl=list(range(-6,7));C={}
for (s,q),r in R.items():
    x=S[f'HDTF_CONFIRM_{s}|query{q}'];ev=E[f'{s}|{q}'];b=[t for p,t in ev if p in BIL];o=[t for p,t in ev if p in OPEN];oth=LAG[f"{s}|{'2' if q=='1' else '1'}"]
    for i,a in enumerate(NM):
        ap=x['real' if a=='real_control' else a]
        if any(v is None or v!=v for v in ap):continue
        w=r['arms'][a]
        for ev_,c,k0,kc in ((b,True,'V0','Vc'),(o,False,'O0','Oc')):
            c0,cc=curve(ap,ev_,[0,oth[i]],c)
            for new,old in ((c0,w.get(k0)),(cc,w.get(kc))):
                m+=1;bad+=(new is None)!=(old is None) or (new is not None and abs(new-old)>1e-9)
        C.setdefault('real' if i==0 else 'frozen' if i==1 else 'lora',{}).setdefault(s,[]).append((curve(ap,b,[oth[i]+d for d in dl]),curve(ap,o,[oth[i]+d for d in dl],False)))
print('reproduced',m-bad,'of',m)
out={}
for g,d in C.items():
    for j,nm in ((0,'bilabial'),(1,'open')):
        M=np.array([[np.mean([c[j][i] for c in v if c[j][i] is not None]) if any(c[j][i] is not None for c in v) else np.nan for i in range(13)] for s,v in sorted(d.items())]);n=(~np.isnan(M)).sum(0)
        mu=np.nanmean(M,0);se=np.nanstd(M,0,ddof=1)/np.sqrt(n);h=stats.t.ppf(.975,n-1)*se;out[f'{g}_{nm}']=dict(shift=dl,mean=mu.round(4).tolist(),half=h.round(4).tolist(),n=n.tolist())
        d0=M[:,6][:,None]-M;loss={dl[i]:(round(float(np.nanmean(d0[:,i])),4),round(float(stats.t.ppf(.975,n[i]-1)*np.nanstd(d0[:,i],ddof=1)/n[i]**.5),4)) for i in (2,3,4,5,7,8,9,10)}
        out[f'{g}_{nm}']['loss_vs_0']=loss;print(g,nm,mu.round(3).tolist(),'n',n.min(),'\n   loss',loss)
json.dump(out,open('r22_shift_result.json','w'))
