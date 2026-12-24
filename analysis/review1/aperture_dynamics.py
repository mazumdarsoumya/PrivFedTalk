import json,os,sys,numpy as np,collections
sys.argv=['x'];sys.path.insert(0,os.path.expanduser('~/r20'));import r20_stats as R
from scipy import stats
H=os.path.expanduser('~/r20/');S=json.load(open(H+'sA/r20_series.json'));T=json.load(open(H+'outA/r20_tracks.json'));Lh={(r['speaker'],r['query'],r['arm']):r['L_hat'] for r in T}
Q=['query1','query2'];sp=sorted({r['speaker'] for r in T});M=collections.defaultdict(lambda:collections.defaultdict(list))
def align(a,b,L):
    n=len(a);t=np.arange(max(0,-L),min(n,n-L));return a[t],b[t+L]
for s in sp:
    for q in Q:
        re=np.array(S[f'{s}|{q}']['real'],float)
        for arm in ['frozen']+R.SEEDS:
            g=np.array(S[f'{s}|{q}'][arm],float);a,b=align(re,g,Lh[(s,q,arm)]);lab='frozen' if arm=='frozen' else 'lora'
            d=dict(amp_ratio=(np.percentile(b,95)-np.percentile(b,5))/(np.percentile(a,95)-np.percentile(a,5)),sd_ratio=b.std()/a.std(),vel_ratio=np.abs(np.diff(b)).mean()/np.abs(np.diff(a)).mean(),vel_corr=np.corrcoef(np.diff(a),np.diff(b))[0,1],
              acc_corr=np.corrcoef(np.diff(a,2),np.diff(b,2))[0,1],corr=np.corrcoef(a,b)[0,1],mae=np.abs(a-b).mean())
            thr=np.percentile(a,5)+.15*(np.percentile(a,95)-np.percentile(a,5));ca,cb=a<=thr,b<=thr   # closed = lowest 15% of the real opening range
            tp=(ca&cb).sum();d['closure_recall']=tp/ca.sum();d['closure_precision']=tp/max(1,cb.sum());d['closure_f1']=2*tp/(ca.sum()+cb.sum())
            for k,v in d.items():M[k][(s,lab)].append(v)
out={}
for k,v in M.items():
    f=np.array([np.mean(v[(s,'frozen')]) for s in sp]);l=np.array([np.mean(v[(s,'lora')]) for s in sp]);r=R.summarize(l-f);out[k]=dict(frozen=float(f.mean()),lora=float(l.mean()),**r)
    print('%-18s frozen %.4f lora %.4f diff %+.4f [%+.4f,%+.4f] up %d down %d p %.2g'%(k,f.mean(),l.mean(),r['mean'],r['lo'],r['hi'],r['n_pos'],r['n_neg'],r['p_signflip']))
json.dump(out,open(H+'dyn.json','w'))
