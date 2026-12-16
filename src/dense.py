from .ann.flat import Flat
from .cache import vectors_for


class Dense:
    def __init__(self,encoder,index=None): self.encoder=encoder; self.index=index if index is not None else Flat()

    def fit(self,documents,cache_dir=None):
        ids=sorted(documents); vectors=vectors_for(self.encoder,ids,documents,cache_dir)
        return self.fit_vectors(ids,vectors)

    def fit_vectors(self,ids,vectors): self.index.fit(ids,vectors); return self

    def search(self,query,k=100): return self.index.search(self.encoder.encode([query],query=True)[0],k)
