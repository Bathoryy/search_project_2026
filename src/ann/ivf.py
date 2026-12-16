import numpy as np
from sklearn.cluster import KMeans
from ..embeddings import normalize
from .flat import check,top


def coarse(x,nlist,seed):
    if not 1<=nlist<=len(x): raise ValueError('Invalid nlist')
    rng=np.random.default_rng(seed)
    sample=x[rng.choice(len(x),min(len(x),max(12000,nlist*20)),replace=False)] if len(x)>max(12000,nlist*20) else x
    model=KMeans(n_clusters=nlist,n_init=1,random_state=seed,max_iter=25).fit(sample)
    labels=np.concatenate([model.predict(x[i:i+8192]) for i in range(0,len(x),8192)]); lists=[np.flatnonzero(labels==i).astype(np.int32) for i in range(nlist)]
    return model.cluster_centers_.astype(np.float32),labels,lists


def probes(centers,q,nprobe):
    if not 1<=nprobe<=len(centers): raise ValueError('Invalid nprobe')
    return np.argsort(((centers-q)**2).sum(axis=1),kind='stable')[:nprobe]


class IVF:
    def __init__(self,nlist=64,nprobe=8,seed=20260605): self.nlist,self.nprobe,self.seed=nlist,nprobe,seed

    def fit(self,ids,vectors):
        self.ids=np.asarray(ids,dtype=str); self.vectors=check(ids,vectors)
        self.centers,_,self.lists=coarse(self.vectors,self.nlist,self.seed); return self

    def search(self,query_vector,k=100,nprobe=None):
        q=normalize(query_vector); chosen=probes(self.centers,q,self.nprobe if nprobe is None else nprobe)
        idx=np.concatenate([self.lists[i] for i in chosen]); self.work=len(idx)
        return top(self.ids[idx],self.vectors[idx]@q,k)

    @property
    def memory_bytes(self): return self.vectors.nbytes+self.centers.nbytes+sum(a.nbytes for a in self.lists)
