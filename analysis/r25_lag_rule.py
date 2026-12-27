import sys,json,glob,os
import numpy as np
def tq(n):
    try:
        from scipy import stats; return stats.t.ppf(.975,n-1)
    except Exception: return {28:2.0518305,8:2.3646243}[n]
def m(c,k): return .5*(c[k+7]+c[k+23])-c[k+15]
def pick(ks,v):
    b=min(v); return sorted([k for k,x in zip(ks,v) if x==b],key=lambda k:(abs(k),k))[0]
R={'A':lambda c:pick(range(-6,7),[-m(c,k) for k in range(-6,7)]),'B':lambda c:pick(range(-15,16),[c[k+15] for k in range(-15,16)]),'C':lambda c:pick(range(-6,7),[c[k+15] for k in range(-6,7)])}
def mm(c,k): return m(c,k) if abs(k)<=7 else np.nan
def run(D,arms_l,fro='frozen'):
    # D[(sp,q,arm)]=curve
    sps=sorted({s for s,_,_ in D}); out={'n':len(sps)}
    allk=[(s,q,a) for s in sps for q in('query1','query2') for a in [fro]+arms_l]
    L={r:{t:R[r](D[t]) for t in allk} for r in R}
    for r in'BC':
        d=[L[r][t]-L['A'][t] for t in allk]; out['agree_A_'+r]=[sum(x==0 for x in d),len(d)]; out['diffs_'+r]=[[*t,L['A'][t],L[r][t]] for t,x in zip(allk,d) if x]
    for name,arms in(('lora',arms_l),('frozen',[fro])):
        V={}
        for r in R:
            for mt,f in(('margin',mm),('dist',lambda c,k:c[k+15])):
                V[r,mt]=np.array([np.mean([.5*(f(D[s,'query2',a],L[r][s,'query1',a])+f(D[s,'query1',a],L[r][s,'query2',a])) for a in arms]) for s in sps])
            out[f'{name}_stable_{r}']=[sum(all(L[r][s,'query1',a]==L[r][s,'query2',a] for a in arms) for s in sps),len(sps)]
            out[f'{name}_mean_{r}']=[float(V[r,'margin'].mean()),float(V[r,'dist'].mean())]
        for r in'BC':
            for mt in('margin','dist'):
                x=V['A',mt]-V[r,mt]; h=tq(len(x))*x.std(ddof=1)/len(x)**.5
                out[f'{name}_A-{r}_{mt}']=[float(x.mean()),float(x.mean()-h),float(x.mean()+h),int((x!=0).sum())]
    return out
