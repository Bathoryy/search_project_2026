"""Lazy constructors for the recorded Test systems and additional Dev variants."""
from functools import cached_property
from pathlib import Path
import json
from .bm25 import BM25, WeightedBM25
from .dense import Dense
from .embeddings import Encoder
from .pipeline import Pipeline
from .reranker import Reranker
from .colbert import ColBERT
from .splade import SPLADE

DEFAULT = 'hybrid_ce'
TEST = ('bm25','bm25_tuned','dense','bm25_ce','dense_ce','hybrid',
        'hybrid_ce','hybrid_convex','hybrid_ann','final','splade','splade_dense','hybrid_colbert')
EXTRA = ('minilm','bge','hybrid_rrf','ivf','pq','ivfpq')

def load_articles(path):
    docs, meta = {}, {}
    with open(path,encoding='utf8') as f:
        for line in f:
            r=json.loads(line)
            d=r['doc_id']
            if d in docs:
                raise ValueError(f'Duplicate {d}')
            docs[d]=r['title']+'\n'+r['abstract']
            meta[d]=(r.get('year'),r.get('authors',''))
    return docs,meta

class Service:
    def __init__(self, docs, cfg, selected, device='auto', cache='data/cache'):
        self.docs, self.cfg, self.sel = docs, cfg, selected
        self.device, self.cache = device, Path(cache)
        self.models = {}
        self.options = selected['search']

    def spec(self,key):
        if self.device=='auto':
            import torch
            self.device='cuda' if torch.cuda.is_available() else 'cpu'
        return self.cfg[key] | {'device':self.device}

    @cached_property
    def title(self):
        return BM25().fit({d:t.splitlines()[0] for d,t in self.docs.items()})

    @cached_property
    def ce(self):
        return Reranker(**self.spec('reranker'))

    @cached_property
    def colbert(self):
        return ColBERT(**self.spec('colbert'))

    def lexical(self,k1,b,w):
        return WeightedBM25(self['bm25'],self.title,k1,b,w)

    def pipe(self, names, scorer=None, **options):
        return Pipeline([self[n] for n in names],self.docs,scorer,**(self.options|options))

    def index(self,kind,**changes):
        from .ann.ivf import IVF
        from .ann.pq import PQ
        from .ann.ivfpq import IVFPQ
        from .ann.cache import fit_cached
        dense=self['dense']
        cls,keys={'ivf':(IVF,['nlist','nprobe']),'pq':(PQ,['m','ks']),
                  'ivfpq':(IVFPQ,['nlist','nprobe','m','ks'])}[kind]
        p={k:self.sel['ann'][k] for k in keys}|changes
        seed=self.cfg['seed']
        model=cls(**p,seed=seed)
        signature={'kind':kind,'seed':seed,**{k:v for k,v in p.items() if k!='nprobe'}}
        fitted,_=fit_cached(model,list(dense.index.ids),dense.index.vectors,self.cache/'ann',signature)
        return Dense(dense.encoder,fitted)

    def __getitem__(self,name):
        if name not in self.models:
            self.models[name]=self.build(name)
        return self.models[name]

    def build(self,name):
        if name=='bm25':
            return BM25(**self.cfg['bm25']).fit(self.docs)
        if name=='bm25_tuned':
            return self.lexical(*map(float,self.sel['lexical'].split(':')))
        enc={'dense':self.sel['encoder'],'minilm':'encoder','bge':'alternative_encoder'}
        if name in enc:
            return Dense(Encoder(**self.spec(enc[name]))).fit(self.docs,self.cache)
        if name in ('ivf','pq','ivfpq'):
            return self.index(name)
        if name=='splade':
            return SPLADE(**self.spec('splade')).fit(self.docs,self.cache)
        if name=='splade_dense':
            return self.pipe(['splade','dense'],fusion='rrf')
        if name=='bm25_ce':
            return self.pipe(['bm25_tuned'],self.ce)
        if name=='dense_ce':
            return self.pipe(['dense'],self.ce)
        if name in ('hybrid_ann','final'):
            return self.pipe(['bm25_tuned','ivfpq'],self.ce if name=='final' else None)
        if name in ('hybrid','hybrid_ce','hybrid_colbert','hybrid_convex','hybrid_rrf'):
            scorer=self.ce if name=='hybrid_ce' else self.colbert if name=='hybrid_colbert' else None
            opts={'fusion':name[7:]} if name in ('hybrid_convex','hybrid_rrf') else {}
            return self.pipe(['bm25_tuned','dense'],scorer,**opts)
        raise KeyError(name)
