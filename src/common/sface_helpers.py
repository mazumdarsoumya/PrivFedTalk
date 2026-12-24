import numpy as np
# Callers must initialize det, rec and selection_records exactly as locked protocol.
def select_geometry(faces, width, height):
    if faces is None or len(faces)==0:
        return None, "no_face"
    if len(faces)==1:
        return 0, "single_face"
    areas=[float(f[2])*float(f[3]) for f in faces]
    if any(not np.isfinite(a) or a<=0 for a in areas):
        return None, "invalid_geometry"
    order=sorted(range(len(areas)),key=lambda j:areas[j],reverse=True)
    j,k=order[:2]
    x,y,w,h=map(float,faces[j][:4])
    cx=(x+w/2)/width; cy=(y+h/2)/height
    if areas[j]>=2*areas[k] and 0.25<=cx<=0.75 and 0.18<=cy<=0.75:
        return j, "dominant_central_face"
    return None, "ambiguous_multiple_faces"
def feature(img, tag):
    _,faces=det.detect(img)
    idx,reason=select_geometry(faces,img.shape[1],img.shape[0])
    selection_records.append(dict(**tag,reason=reason,selected_index=idx,
        boxes=[] if faces is None else [list(map(float,f[:4])) for f in faces],
        detector_confidences=[] if faces is None else [float(f[-1]) for f in faces]))
    if idx is None:
        return None, reason
    aligned=rec.alignCrop(img,faces[idx])
    v=np.asarray(rec.feature(aligned),dtype=np.float64).reshape(-1)
    norm=np.linalg.norm(v)
    if not np.isfinite(v).all() or norm<=0: return None,"invalid_feature"
    return v/norm,"ok"
def cos(x,y): return float(np.clip(np.dot(x,y),-1,1))
