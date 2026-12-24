import zipfile, pickle, numpy as np
DT={'FloatStorage':np.float32,'DoubleStorage':np.float64,'HalfStorage':np.float16,'LongStorage':np.int64,'IntStorage':np.int32,'BFloat16Storage':np.uint16}
class _S:
    def __init__(s,name): s.name=name
def load(path):
    z=zipfile.ZipFile(path); root=z.namelist()[0].split('/')[0]
    pk=[n for n in z.namelist() if n.endswith('data.pkl')][0]
    class U(pickle.Unpickler):
        def find_class(s,mod,name):
            if name=='_rebuild_tensor_v2':
                def rb(st,off,size,stride,*a):
                    arr=st; n=int(np.prod(size)) if size else 1
                    flat=arr[off:off+ (max((sz-1)*sd for sz,sd in zip(size,stride))+1 if size else 1)]
                    return np.lib.stride_tricks.as_strided(arr[off:],shape=size,strides=[x*arr.itemsize for x in stride]).copy()
                return rb
            if name in DT: return _S(name)
            if mod=='collections' and name=='OrderedDict':
                import collections; return collections.OrderedDict
            if mod=='torch' and name=='device': return lambda *a: None
            return super().find_class(mod,name)
        def persistent_load(s,pid):
            _,st,key,loc,numel=pid
            dt=DT[st.name if isinstance(st,_S) else st.__name__]
            return np.frombuffer(z.read(f'{root}/data/{key}'),dtype=dt)
    return U(z.open(pk)).load()
