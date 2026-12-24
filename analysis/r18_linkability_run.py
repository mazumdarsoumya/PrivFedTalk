# R18 (locked protocol SHA-256 14ae0983...901c). Same attack and statistics as privacy/linkability.audit,
# computed through a 96x96 Gram matrix accumulated layer by layer to fit in memory. Noise: one independent
# draw per adapter per noise level (the reference implementation draws per seed pair; same distribution per pair).
# Usage: put the 96 R15 adapter .pt files in ~/r18ck, then: python r18_linkability_run.py clean ; python r18_linkability_run.py <0..15>
import glob,os,json,itertools,numpy as np
from scipy.optimize import brentq
import ptload
from privacy import dp
items=[]
for p in sorted(glob.glob(os.path.expanduser('~/r18ck/*.pt'))):
    d=ptload.load(p); items.append((d['speaker'],int(d['seed']),{k:(v['A'].astype(np.float64),v['B'].astype(np.float64)) for k,v in d['state'].items()},int(d['arm']['rank'])))
seeds=[42,123,2026]; spk=sorted({i[0] for i in items}); full=[s for s in spk if all(any(i[0]==s and i[1]==k for i in items) for k in seeds)]
items=[i for i in items if i[0] in full]; idx={(i[0],i[1]):n for n,i in enumerate(items)}; N=len(items)
layers=sorted(items[0][2]); r=items[0][3]
# exact clean Gram from factors: <B1A1,B2A2>/r^2 = trace((B1^T B2)(A2 A1^T))/r^2
G0=np.zeros((N,N))
for l in layers:
    A=[it[2][l][0] for it in items]; B=[it[2][l][1] for it in items]
    for a in range(N):
        for b in range(a,N):
            v=np.trace((B[a].T@B[b])@(A[b]@A[a].T))/r**2; G0[a,b]=G0[b,a]=G0[a,b]+v if False else v+G0[a,b]
norms=np.sqrt(np.diag(G0)); dim=sum(it[2][l][1].shape[0]*it[2][l][0].shape[1] for l in layers for it in items[:1])
def stats_from_gram(G):
    nr=np.sqrt(np.diag(G)); S=G/np.outer(nr,nr); res=[]
    for g,p in itertools.permutations(seeds,2):
        gi=[idx[(s,g)] for s in full]; pi=[idx[(s,p)] for s in full]
        M=S[np.ix_(pi,gi)]; pos=np.diag(M); neg=M[~np.eye(len(M),dtype=bool)]
        res.append(dict(top1=float(np.mean(np.argmax(M,1)==np.arange(len(M)))),auc=float(np.mean(pos[:,None]>neg[None,:])+0.5*np.mean(pos[:,None]==neg[None,:])),same_mean=float(pos.mean()),diff_mean=float(neg.mean())))
    o={k:float(np.mean([x[k] for x in res])) for k in res[0]}; o.update(n_speakers=len(full),chance_top1=1/len(full),pairs=len(res)); return o
C=float(np.median(norms)); scale=np.minimum(1.0,C/norms)
def noisy_gram(sigma,rng):
    G=np.zeros((N,N))
    for l in layers:
        full_=np.stack([(it[2][l][1]@it[2][l][0]/r).ravel()*scale[n] for n,it in enumerate(items)]).astype(np.float32)
        for c0 in range(0,full_.shape[1],262144):
            X=full_[:,c0:c0+262144].copy()
            if sigma>0: X+=rng.standard_normal(X.shape,dtype=np.float32)*np.float32(sigma*C)
            G+=(X@X.T).astype(np.float64)
        del full_
    return G
res=dict(n_adapters=N,n_speakers=len(full),excluded=sorted(set(spk)-set(full)),dim=int(dim),norm_median=C,norm_min=float(norms.min()),norm_max=float(norms.max()),clean=stats_from_gram(G0))
import sys
levels=[('eps',e) for e in [0.5,1,2,4,8,16,32,64,128]]+[('sigma',s) for s in [0.0,1e-3,3e-3,1e-2,3e-2,0.1,0.3]]
part=sys.argv[1]
if part=='clean':
    res['clip_C']=C; json.dump(res,open(os.path.expanduser('~/r18_clean.json'),'w'),indent=1); print(json.dumps(res))
else:
    i=int(part); kind,v=levels[i]
    rng=np.random.default_rng([18018,i])
    s=brentq(lambda x: dp.analytic_gaussian_epsilon(x,1e-5)-v,0.02,1e4) if kind=='eps' else v
    o=dict(epsilon=v if kind=='eps' else None,sigma=s,**stats_from_gram(noisy_gram(s,rng)))
    json.dump(o,open(os.path.expanduser(f'~/r18_level{i:02d}.json'),'w')); print(json.dumps(o))
