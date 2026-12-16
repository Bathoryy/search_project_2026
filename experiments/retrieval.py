from pathlib import Path
from src.embeddings import Encoder
from src.dense import Dense
from src.reranker import Reranker
from src.pipeline import Pipeline
from src.ann.ivfpq import IVFPQ
from src.cache import vectors_for
from src.ann.cache import fit_cached


def make_systems(cfg,docs,base,dense,ann,reranker,lexical=None,search=None):
    lexical=base if lexical is None else lexical
    options=cfg['search'] if search is None else search
    def pipe(retrievers,ce=None,**overrides): return Pipeline(retrievers,docs,ce,**(options|overrides))
    systems={'bm25':base,'dense':dense,'hybrid':pipe([lexical,dense]),'bm25_ce':pipe([lexical],reranker),'dense_ce':pipe([dense],reranker),'hybrid_ce':pipe([lexical,dense],reranker),'hybrid_convex':pipe([lexical,dense],fusion='convex'),'hybrid_ann':pipe([lexical,ann]),'final':pipe([lexical,ann],reranker)}
    if lexical is not base: systems['bm25_tuned']=lexical
    if options.get('fusion')=='convex': systems['hybrid_rrf']=pipe([lexical,dense],fusion='rrf')
    return systems,pipe


def make_ann(cfg,encoder,ids,vectors,params=None):
    p=params or cfg['ann']; model=IVFPQ(**p,seed=cfg['seed'])
    model,_=fit_cached(model,ids,vectors,Path(cfg['data'])/'cache'/'ann',{'kind':'ivfpq','seed':cfg['seed'],**{k:v for k,v in p.items() if k!='nprobe'}})
    return Dense(encoder,model)


def build_systems(cfg,docs,base,encoder=None,reranker=None):
    encoder=encoder if encoder is not None else Encoder(**cfg['encoder'])
    reranker=reranker if reranker is not None else Reranker(**cfg['reranker'],cache_path=str(Path(cfg['data'])/'cache'/'reranker.sqlite'))
    ids=sorted(docs); vectors=vectors_for(encoder,ids,docs,Path(cfg['data'])/'cache'); dense=Dense(encoder).fit_vectors(ids,vectors)
    ann=make_ann(cfg,encoder,ids,vectors)
    systems,pipe=make_systems(cfg,docs,base,dense,ann,reranker)
    return systems,{'ids':ids,'vectors':vectors,'encoder':encoder,'reranker':reranker,'dense':dense,'ann':ann,'pipe':pipe,'lexical':base}


def add_extras(cfg,docs,systems,context):
    if 'splade' in cfg:
        from src.splade import SPLADE
        sparse=SPLADE(**cfg['splade']).fit(docs,Path(cfg['data'])/'cache')
        systems['splade']=sparse
        systems['splade_dense']=context['pipe']([sparse,context['dense']],fusion='rrf')
    if 'colbert' in cfg:
        from src.colbert import ColBERT
        cb=ColBERT(**cfg['colbert'])
        systems['hybrid_colbert']=context['pipe']([context['lexical'],context['dense']],cb)
        context['colbert']=cb
    return systems,context
