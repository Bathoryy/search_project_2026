import hashlib
import json
from pathlib import Path
from time import perf_counter
import numpy as np


def fit_cached(model,ids,x,root,signature):
    root=Path(root); root.mkdir(parents=True,exist_ok=True)
    h=hashlib.sha256(json.dumps(['ann-v2',signature,list(map(str,ids))],sort_keys=True).encode()); h.update(memoryview(np.ascontiguousarray(x)).cast('B'))
    path=root/(h.hexdigest()+'.npz')
    if path.exists():
        with np.load(path,allow_pickle=False) as data:
            model.ids=np.asarray(ids,dtype=str)
            if 'vectors' in data: model.vectors=data['vectors']
            if 'centers' in data:
                model.centers=data['centers']; model.lists=list(np.split(data['members'],data['offsets'][1:-1]))
            if 'codes' in data:
                model.codes=data['codes']; model.quantizer.books=data['books']; model.quantizer.width=model.quantizer.books.shape[-1]
            return model,float(data['build_seconds'])
    start=perf_counter(); model.fit(ids,x); seconds=perf_counter()-start
    arrays={'build_seconds':np.array(seconds)}
    if hasattr(model,'vectors'): arrays['vectors']=model.vectors
    if hasattr(model,'centers'):
        arrays['centers']=model.centers; arrays['members']=np.concatenate(model.lists); arrays['offsets']=np.r_[0,np.cumsum([len(a) for a in model.lists])]
    if hasattr(model,'codes'): arrays['codes']=model.codes; arrays['books']=model.quantizer.books
    tmp=path.with_suffix('.tmp')
    with tmp.open('wb') as f: np.savez(f,**arrays)
    tmp.replace(path)
    return model,seconds
