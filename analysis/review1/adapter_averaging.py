import os,sys,glob,re,numpy as np
sys.path.insert(0,os.path.expanduser('~'));import ptload,inspect
fs=sorted(glob.glob(os.path.expanduser('~/r18ck/*.pt')));load=[f for n,f in inspect.getmembers(ptload,inspect.isfunction) if 'load' in n][0]
for seed in ('42','123','2026'):
    X=[load(f)['state'] for f in fs if f.endswith(f'seed{seed}.pt')];Ls=list(X[0]);e2=f2=d2=n2=0;cl=[]
    for l in Ls:
        A=[np.asarray(x[l]['A'],float) for x in X];B=[np.asarray(x[l]['B'],float) for x in X];N=len(A);r=A[0].shape[0]
        # stacked factors: effective mean = (1/N) sum BiAi ; factor mean = Bbar Abar
        SB=np.concatenate(B,1)/N;SA=np.concatenate(A,0);Ab=sum(A)/N;Bb=sum(B)/N
        G=lambda b1,a1,b2,a2:float(np.sum((b1.T@b2)*(a1@a2.T)))/r**2
        ee=G(SB,SA,SB,SA);ff=G(Bb,Ab,Bb,Ab);ef=G(SB,SA,Bb,Ab);e2+=ee;f2+=ff;d2+=ee+ff-2*ef;cl.append([G(b,a,b,a) for a,b in zip(A,B)])
    n=np.sqrt(np.sum(cl,0));print('seed',seed,'N',N,'median client norm %.4f effective-mean norm %.4f factor-mean norm %.4f rel diff %.4f retained %.3f'%(np.median(n),e2**.5,f2**.5,(d2/e2)**.5,e2**.5/np.median(n)))
