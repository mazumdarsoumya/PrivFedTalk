
import sys,json
src=open(sys.argv[6]).read();exec(compile(src[:src.index("sf.det=")],'g','exec'))
print([l for l in open('/proc/cpuinfo') if 'model name' in l][0].strip(),torch.__version__,'avx512' in open('/proc/cpuinfo').read())
CASE=[('HDTF_CONFIRM_005','frozen',37,0.06534310992328811,0.06465636405139524),('HDTF_CONFIRM_006','lora123',65,0.05888683218425787,0.05795307425986881)]
head=pose_model.head;orig=head.decode;st={'swap':None,'out':None}
def fwd(o):
    x,y=o;x,y=x.clone(),y.clone();st['out']=(x.clone(),y.clone())
    if st['swap']:
        ax,kp,b1,b2=st['swap'];t=(x,y)[ax];t[...,kp,b2]=t[...,kp,b1]+1.0
    return orig((x,y))
head.decode=fwd
def rd(p,j):
    c=cv2.VideoCapture(str(p));
    for i in range(j+1):ok,f=c.read()
    return f
box={r['speaker']:tuple(r['box']) for r in json.loads((private/'reference_geometry.json').read_text())};out_=[]
for sp,arm,j,old,new in CASE:
    d=work/'av_clips'/sp/'query1';ref=cv2.imread(str(d/'ref.png'));rp=landmarks(ref);w,_=align_target(rd(d/'real_control.mkv',j),ref,rp,box[sp]);pts=full_landmarks(w);g=rd(private/'renders'/sp/'query1'/(arm+'.mkv'),j)
    base=geom_error(full_landmarks(g),pts);o=[t.clone() for t in st['out']];print(sp,arm,j,'archive',old,'shard',new,'here',repr(base))
    c=[]
    for ax in (0,1):
        for kp in list(range(23+27,23+30))+list(range(23+36,23+68)):
            v,b=torch.topk(o[ax].reshape(-1,o[ax].shape[-2],o[ax].shape[-1])[0,kp],2);c.append((float((v[0]-v[1])/v[0].abs()),ax,kp,int(b[0]),int(b[1])))
    c.sort();print('smallest relative gaps',c[:6])
    for gap,ax,kp,b1,b2 in [(g_,x_,k_,p_,q_) for g_,x_,k_,m_,n_ in c[:3] for p_,q_ in ((m_,n_),(n_,m_))]:
        st['swap']=(ax,kp,b1,b2);e=geom_error(full_landmarks(g),pts);st['swap']=None
        hit=[n for n,x in (('archive',old),('shard',new)) if abs(e-x)<1e-9];print(' swap',('x','y')[ax],'landmark',kp-23,'bins',b1,b2,'gap %.2e'%gap,'nmle',repr(e),'MATCH '+hit[0] if hit else '')
