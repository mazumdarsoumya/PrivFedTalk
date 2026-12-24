"""Qualitative comparison tiles from the R19-A renders. Rule: R19_QUAL_RULE.md."""
import json,zipfile,cv2,numpy as np
Z=zipfile.ZipFile('/mnt/user-data/uploads/Downloads/PrivFedTalk_R19A_PRIVATE_MEDIA.zip');man=[n for n in Z.namelist() if n.endswith('.mp4')]
V={(r['speaker'],r['arm']):r['lag'] for r in json.load(open('/home/claude/r19s/result/r19_per_speaker.json'))};LG=json.load(open('/home/claude/r22/lags.json'));Q=json.load(open('/home/claude/r22/run/qual_index.json'))
C=['latentsync15','wav2lip','sadtalker','videoretalking']
def frames(n):
    open('t.mp4','wb').write(Z.read(n));c=cv2.VideoCapture('t.mp4');o=[]
    while True:
        ok,f=c.read()
        if not ok:return o
        o.append(f)
rows=[];rep={}
for s in('006','010','020'):
    T=cv2.imread(f'/home/claude/r22/run/qual_{s}.png');fr={c:frames(next(n for n in man if f'CONFIRM_{s}/' in n and n.endswith(c+'.mp4'))) for c in C}
    ref=fr['wav2lip'][0];tl=T[:240,240:480][:110];best=(9,)  # frozen tile, upper part (static enrollment frame)
    for w in range(120,420):
        t=cv2.resize(tl,(w,int(round(w*110/240))),interpolation=cv2.INTER_AREA)
        if t.shape[0]>=512:break
        r=cv2.matchTemplate(ref,t,cv2.TM_SQDIFF_NORMED);m,_,l,_=cv2.minMaxLoc(r)
        if m<best[0]:best=(m,w,l)
    m,w,(x,y)=best;h=min(w,512-y);rep[s]=dict(box=[x,y,w,h],err=round(float(m),5))
    for i,t in enumerate(Q[s]['frames']):
        tile=[T[240*i:240*(i+1),0:240],T[240*i:240*(i+1),720:960]];kr=LG[s+'|1'][0];u=[]
        for c in C:
            j=t+kr-V[s,c];u.append(j);tile.append(cv2.resize(fr[c][j][y:y+h,x:x+w],(240,240),interpolation=cv2.INTER_CUBIC))
        rows.append(np.hstack(tile));rep[s][f'frame{t}']=dict(zip(C,u))
    assert Q[s]['L']==kr-V[s,'lora42']
print(json.dumps(rep));json.dump(rep,open('r19_qual_index.json','w'))
g=np.full((10,1440,3),255,np.uint8);out=[]
for i in(0,2,4):out+=[rows[i],rows[i+1]]+([g] if i<4 else [])
cv2.imwrite('fig_generators.jpg',np.vstack(out),[cv2.IMWRITE_JPEG_QUALITY,92])
