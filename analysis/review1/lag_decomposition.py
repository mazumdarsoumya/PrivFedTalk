import json,glob,os,numpy as np,collections
from scipy import stats
H=os.path.expanduser('~'); LG=list(range(-6,7))
def m(c,k): i=k+15; return .5*(c[i-8]+c[i+8])-c[i]
def lag(c):
    v=[m(c,k) for k in LG]; b=max(v); return sorted([k for k,x in zip(LG,v) if x==b],key=lambda k:(abs(k),k))[0]
q=collections.defaultdict(dict)
for r in json.load(open(H+'/r15_sync_qualification.json')): q[r['speaker']][r['query']]=r['passed']
S=sorted(s for s,v in q.items() if all(v.values())); C={}
for f in glob.glob(H+'/r16stage/**/sync/*_aligned_distances.npz',recursive=True):
    b=os.path.basename(f)[:-len('_aligned_distances.npz')].split('_'); C[('_'.join(b[:3]),b[3],'_'.join(b[4:]))]=np.load(f)['interior_curve']
A=['lora42','lora123','lora2026']; Q=['query1','query2']; o=dict(query1='query2',query2='query1')
def ci(d): d=np.asarray(d,float); h=stats.t.ppf(.975,len(d)-1)*d.std(ddof=1)/len(d)**.5; return [round(float(x),3) for x in (d.mean(),d.mean()-h,d.mean()+h)]
K={k:lag(c) for k,c in C.items()}
P=collections.defaultdict(list)
for s in S:
    others=[t for t in S if t!=s]
    for name in ('none','global_loso','source_only','residual_plus_source','speaker','oracle'):
        x=[]
        for y in Q:
            for a in A:
                c=C[(s,y,a)]
                if name=='none': k=0
                elif name=='global_loso':
                    G=[np.mean([m(C[(t,z,e)],k) for t in others for z in Q for e in A]) for k in LG]; k=LG[int(np.argmax(G))]
                elif name=='source_only': k=K[(s,y,'real_control')]
                elif name=='residual_plus_source': k=K[(s,y,'real_control')]+int(np.median([K[(t,z,e)]-K[(t,z,'real_control')] for t in others for z in Q for e in A]))
                elif name=='speaker': k=K[(s,o[y],a)]
                else: k=max(LG,key=lambda k:m(c,k))
                x.append(m(c,max(-6,min(6,k))))
        P[name].append(np.mean(x))
R=dict(n=len(S)); print('n',len(S))
for n,v in P.items(): R[n]=ci(v); print(n,R[n])
for a,b in (('speaker','global_loso'),('speaker','residual_plus_source'),('residual_plus_source','source_only'),('oracle','speaker')): R[a+'-'+b]=ci(np.array(P[a])-np.array(P[b])); print(a,'-',b,R[a+'-'+b])
res={(s,y):K[(s,y,'frozen')]-K[(s,y,'real_control')] for s in S for y in Q}
print('residual k_gen-k_real',sorted(collections.Counter(res.values()).items()),'same both queries',sum(res[(s,'query1')]==res[(s,'query2')] for s in S),'within1',sum(abs(res[(s,'query1')]-res[(s,'query2')])<=1 for s in S))
kr={s:[K[(s,y,'real_control')] for y in Q] for s in S}; kg={s:[K[(s,y,'frozen')] for y in Q] for s in S}
print('real lag same both',sum(v[0]==v[1] for v in kr.values()),'gen same',sum(v[0]==v[1] for v in kg.values()))
a=[np.mean(kr[s]) for s in S]; b=[np.mean(kg[s]) for s in S]; print('corr real vs gen lag across speakers',stats.pearsonr(a,b),'var gen',np.var(b,ddof=1),'var residual',np.var(np.array(b)-a,ddof=1),'var real',np.var(a,ddof=1))
# real control: margin at 0, sensitivity on qualification, synthetic shift check
sh=[]
for f in glob.glob(H+'/r16stage/**/sync/*_source_*_distances.npz',recursive=True):
    b=os.path.basename(f)[:-len('_distances.npz')]; v=8 if 'plus8' in b else -8; key=b.replace('_source_plus8','').replace('_source_minus8','')
    sh.append((key,v,int(np.argmin(np.load(f)['interior_curve']))-15))
base={'_'.join(k):int(np.argmin(c))-15 for k,c in C.items()}
print('synthetic shifts available',len(sh)); 
if sh: print(collections.Counter((v,x-base[k]) for k,v,x in sh if k in base))
json.dump(R,open(H+'/r20/lagdec.json','w'))
