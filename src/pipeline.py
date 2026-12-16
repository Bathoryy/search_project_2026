from .fusion import rrf,convex
from .inverted_index import tokenize
import math


class Pipeline:
    def __init__(self,retrievers,documents,reranker=None,candidate_k=100,depth=50,fusion='rrf',c=60,alpha=0.5):
        self.retrievers=retrievers; self.documents=documents; self.reranker=reranker
        self.candidate_k=candidate_k; self.depth=depth; self.fusion=fusion; self.c=c; self.alpha=alpha

    def search(self,query,k=100):
        rankings=[r.search(query,max(k,self.candidate_k)) for r in self.retrievers]
        n=max(k,self.candidate_k)
        if len(rankings)==1: fused=rankings[0]
        elif self.fusion=='rrf': fused=rrf(rankings,n,self.c)
        elif self.fusion=='convex': fused=convex(rankings,n,self.alpha)
        elif self.fusion=='adaptive':
            lexical=self.retrievers[0]
            index=getattr(lexical,'index',None) or lexical.body.index
            terms=set(tokenize(query))
            idf=sum(math.log1p((index.n-len(index.postings.get(t,{}))+0.5)/(len(index.postings.get(t,{}))+0.5)) for t in terms)/max(1,len(terms))
            weight=min(0.85,max(0.15,0.2+0.65*idf/max(1,math.log1p(index.n))))
            fused=convex(rankings,n,weight)
        else: raise ValueError('Unknown fusion')
        if self.reranker and self.depth:
            head=self.reranker.rerank(query,fused[:self.depth],self.documents,self.depth)
            return (head+fused[self.depth:])[:k]
        return fused[:k]
