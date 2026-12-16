import numpy as np
from ..embeddings import normalize


def check(ids,vectors):
    x=normalize(vectors)
    if x.ndim!=2 or len(ids)!=len(x) or not len(x) or len(set(ids))!=len(ids): raise ValueError('Invalid IDs/vectors')
    if np.any(np.linalg.norm(x,axis=1)<0.99): raise ValueError('Zero vectors unsupported')
    return x


def top(ids,scores,k):
    scores=np.asarray(scores); ids=np.asarray(ids,dtype=str)
    k=max(0,min(k,len(ids)))
    if not k: return []
    if k<len(ids):
        threshold=np.partition(scores,len(scores)-k)[len(scores)-k]
        inds=np.flatnonzero(scores>=threshold)
    else: inds=np.arange(len(ids))
    order=inds[np.lexsort((ids[inds],-scores[inds]))][:k]
    return [(str(ids[i]),float(scores[i])) for i in order]


class Flat:
    def fit(self,ids,vectors):
        self.ids=np.asarray(ids,dtype=str); self.vectors=check(ids,vectors); return self

    def search(self,query_vector,k=100):
        self.work=len(self.ids)
        return top(self.ids,self.vectors@normalize(query_vector),k)

    @property
    def memory_bytes(self): return self.vectors.nbytes
