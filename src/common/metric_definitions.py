"""Pure numeric scoring functions. The R7 detector, alignment, ROI and metric
functions are retained separately from the historical runner; detector failures
are explicitly missing. Inputs must already be on the fixed R7-aligned canvas.
"""
import numpy as np
IDX=np.array([27,28,29,36,39,42,45])
def similarity(src,dst):
    x=src-src.mean(0);y=dst-dst.mean(0);u,s,vt=np.linalg.svd(x.T@y);R=vt.T@u.T
    if np.linalg.det(R)<0:vt[-1]*=-1;R=vt.T@u.T
    scale=float((y*(x@R.T)).sum()/(x*x).sum());assert .70<=scale<=1.40
    A=scale*R;t=dst.mean(0)-A@src.mean(0);pred=src@A.T+t
    eye=max(1.,float(np.linalg.norm(dst[-1]-dst[-4])));err=float(np.sqrt(np.mean(np.sum((pred-dst)**2,axis=1)))/eye);assert err<=.12
    return np.column_stack((A,t)),err
def align_mouth(g,r):
    M,_=similarity(g[IDX].astype(np.float32),r[IDX].astype(np.float32));g=g@M[:,:2].T+M[:,2]
    eye=float(np.linalg.norm(r[36:42].mean(0)-r[42:48].mean(0)));assert eye>1
    return g,r,eye
def nmle(g,r):
    g,r,e=align_mouth(g,r);return float(np.linalg.norm(g[48:68]-r[48:68],axis=1).mean()/e)
def lip_motion(g,r):
    # Outer and inner vertical aperture: a prospectively defined CSLD/PCLD-style proxy, not a claimed reproduction.
    g,r,e=align_mouth(g,r)
    def f(p):return [np.mean([np.linalg.norm(p[a]-p[b]) for a,b in ((50,58),(51,57),(52,56))])/e,np.mean([np.linalg.norm(p[a]-p[b]) for a,b in ((61,67),(62,66),(63,65))])/e]
    return f(g),f(r),g[48:68]/e,r[48:68]/e
def corr(x,y):
    x=np.asarray(x);y=np.asarray(y)
    if len(x)!=200 or len(y)!=200 or not np.isfinite(x).all() or not np.isfinite(y).all() or np.std(x)<=1e-12 or np.std(y)<=1e-12:return None
    return float(np.corrcoef(x,y)[0,1])
def jitter(p):
    p=np.asarray(p);assert p.shape==(200,20,2) and np.isfinite(p).all()
    return float(np.linalg.norm(np.diff(p,n=2,axis=0),axis=-1).mean())
def jitter_error(g,r):return abs(jitter(g)-jitter(r))
def fixed_lag_margin(aligned,minus8,plus8):
    # Equal interior across all conditions; positive means aligned audio is closer.
    a,m,p=[np.asarray(x,dtype=float) for x in (aligned,minus8,plus8)]
    assert all(x.shape==(195,31) and np.isfinite(x).all() for x in (a,m,p))
    return float((m[15:-15,15].mean()+p[15:-15,15].mean())/2-a[15:-15,15].mean())
