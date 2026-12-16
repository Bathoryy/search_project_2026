import numpy as np
from ..embeddings import normalize
from .flat import check,top
from .ivf import coarse,probes
from .pq import Quantizer


class IVFPQ:
    def __init__(self,nlist=64,nprobe=8,m=16,ks=256,seed=20260605):
        self.nlist,self.nprobe,self.seed=nlist,nprobe,seed; self.quantizer=Quantizer(m,ks,seed)

    def fit(self,ids,vectors):
        self.ids=np.asarray(ids,dtype=str); x=check(ids,vectors)
        self.centers,labels,self.lists=coarse(x,self.nlist,self.seed)
        residual=x-self.centers[labels]
        self.codes=self.quantizer.fit(residual).encode(residual); return self

    def search(self,query_vector,k=100,nprobe=None):
        q=normalize(query_vector); chosen=probes(self.centers,q,self.nprobe if nprobe is None else nprobe)
        indices=[]; distances=[]
        for i in chosen:
            idx=self.lists[i]; indices.append(idx)
            distances.append(self.quantizer.distances(q-self.centers[i],self.codes[idx]))
        idx=np.concatenate(indices); self.work=len(idx)
        return top(self.ids[idx],-np.concatenate(distances),k)

    @property
    def memory_bytes(self): return self.codes.nbytes+self.quantizer.books.nbytes+self.centers.nbytes+sum(a.nbytes for a in self.lists)
