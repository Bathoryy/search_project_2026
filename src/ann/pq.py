import numpy as np
from sklearn.cluster import KMeans
from ..embeddings import normalize
from .flat import check,top


class Quantizer:
    def __init__(self,m=16,ks=256,seed=20260605): self.m,self.ks,self.seed=m,ks,seed

    def fit(self,x):
        n,d=x.shape
        if not 1<=self.m<=d or d%self.m or not 1<=self.ks<=min(n,256): raise ValueError('Invalid PQ dimensions/codebook')
        self.width=d//self.m; self.books=[]
        for j in range(self.m):
            part=x[:,j*self.width:(j+1)*self.width]
            if len(part)>16000: part=part[np.random.default_rng(self.seed+j).choice(len(part),16000,replace=False)]
            model=KMeans(n_clusters=self.ks,n_init=1,max_iter=25,random_state=self.seed+j).fit(part)
            self.books.append(model.cluster_centers_.astype(np.float32))
        self.books=np.stack(self.books); return self

    def encode(self,x,batch=2048):
        codes=np.empty((len(x),self.m),dtype=np.uint8)
        for j,book in enumerate(self.books):
            for start in range(0,len(x),batch):
                part=x[start:start+batch,j*self.width:(j+1)*self.width]
                dist=(part**2).sum(1)[:,None]+(book**2).sum(1)[None,:]-2*part@book.T
                codes[start:start+len(part),j]=dist.argmin(axis=1)
        return codes

    def distances(self,q,codes):
        table=((self.books-q.reshape(self.m,1,self.width))**2).sum(axis=2)
        return table[np.arange(self.m)[None,:],codes].sum(axis=1)

    def decode(self,codes): return self.books[np.arange(self.m)[None,:],codes].reshape(len(codes),-1)


class PQ:
    def __init__(self,m=16,ks=256,seed=20260605): self.quantizer=Quantizer(m,ks,seed)

    def fit(self,ids,vectors):
        self.ids=np.asarray(ids,dtype=str); x=check(ids,vectors)
        self.codes=self.quantizer.fit(x).encode(x); return self

    def search(self,query_vector,k=100):
        self.work=len(self.ids)
        return top(self.ids,-self.quantizer.distances(normalize(query_vector),self.codes),k)

    @property
    def memory_bytes(self): return self.codes.nbytes+self.quantizer.books.nbytes
