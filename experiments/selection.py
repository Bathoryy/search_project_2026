from pathlib import Path
from src.bm25 import BM25,WeightedBM25
from src.dense import Dense
from src.embeddings import Encoder
from src.evaluation import evaluate,summarize
from src.pipeline import Pipeline
from experiments.retrieval import make_systems,make_ann
from scripts.pooling import build_pool
from src.cache import vectors_for


def candidates(cfg,docs,base,context,fixture=False):
    title=BM25().fit({d:t.splitlines()[0] for d,t in docs.items()})
    lexical={}
    for k1,b in cfg['bm25_grid']:
        for w in cfg['title_weights']:
            lexical[f'{k1}:{b}:{w}']=WeightedBM25(base,title,k1,b,w)
    encoders={'encoder':context['dense']}
    if not fixture:
        for name in ('alternative_encoder','third_encoder'):
            enc=Encoder(**cfg[name]); encoders[name]=Dense(enc).fit(docs,Path(cfg['data'])/'cache')
    return lexical,encoders


def tune(cfg,docs,base,context,dev,initial,annotate_rows,fixture=False):
    lexical,encoders=candidates(cfg,docs,base,context,fixture)
    def assess(models,judgments):
        rows=build_pool(models,dev,docs,depth=cfg['pool_depth'],seed=cfg['seed'],existing=judgments)
        labels=annotate_rows(rows)
        results={}
        for n,m in models.items():
            per,_,times=evaluate(m,dev,labels,cfg['search']['candidate_k']); results[n]=summarize(per)|times
        print('Dev candidates:',list(models),flush=True)
        return results,labels
    def best(table): return max(table,key=lambda n:table[n]['ndcg@10'])
    tab_l,qrels=assess({'baseline':base}|lexical,initial)
    tab_e,qrels=assess(encoders,qrels)
    lk=best(tab_l); ek=best(tab_e); lex=base if lk=='baseline' else lexical[lk]; dense=encoders[ek]
    models={}; settings={}
    def add(name,**kw):
        settings[name]=kw; models[name]=Pipeline([lex,dense],docs,**(cfg['search']|kw))
    for c in cfg['rrf_constants']: add(f'rrf_{c}',fusion='rrf',c=c)
    for a in cfg['convex_alphas']: add(f'convex_{a}',fusion='convex',alpha=a)
    add('adaptive',fusion='adaptive')
    tab_f,qrels=assess(models,qrels); fk=best(tab_f); opts=cfg['search']|settings[fk]
    depths={str(d):Pipeline([lex,dense],docs,context['reranker'],**(opts|{'depth':d})) for d in cfg['rerank_depths']}
    tab_d,qrels=assess(depths,qrels)
    dk=best(tab_d); opts=opts|{'depth':int(dk)}
    vectors=dense.index.vectors; ids=list(dense.index.ids)
    ann=context['ann'] if ek=='encoder' else make_ann(cfg,dense.encoder,ids,vectors)
    class Probe:
        def __init__(self,n): self.n=n
        def search(self,q,k=100): return ann.index.search(dense.encoder.encode([q],query=True)[0],k,nprobe=self.n)
    probes={str(n):Pipeline([lex,Probe(n)],docs,context['reranker'],**opts) for n in cfg['ann_probes'] if n<=cfg['ann']['nlist']}
    tab_a,qrels=assess(probes,qrels); nk=best(tab_a); ann.index.nprobe=int(nk)
    systems,pipe=make_systems(cfg,docs,base,dense,ann,context['reranker'],lex,opts)
    selected={'lexical':lk,'encoder':ek,'fusion':fk,'depth':int(dk),'nprobe':int(nk),'search':opts,'ann':cfg['ann']|{'nprobe':int(nk)}}
    context=context|{'ids':ids,'vectors':vectors,'encoder':dense.encoder,'dense':dense,'ann':ann,'pipe':pipe,'lexical':lex,'selection':selected,'tuning':{'bm25':tab_l,'encoders':tab_e,'fusion':tab_f,'reranking':tab_d,'ann_probes':tab_a}}
    return systems,context,qrels


def restore(cfg,docs,base,context,selected):
    lk=selected['lexical']; ek=selected['encoder']
    if lk=='baseline': lex=base
    else:
        k1,b,w=map(float,lk.split(':'))
        lex=WeightedBM25(base,BM25().fit({d:t.splitlines()[0] for d,t in docs.items()}),k1,b,w)
    if ek=='encoder': dense=context['dense']; ann=context['ann']
    else:
        dense=Dense(Encoder(**cfg[ek])).fit(docs,Path(cfg['data'])/'cache')
        ann=make_ann(cfg,dense.encoder,list(dense.index.ids),dense.index.vectors,selected['ann'])
    ann.index.nprobe=selected['nprobe']
    systems,pipe=make_systems(cfg,docs,base,dense,ann,context['reranker'],lex,selected['search'])
    return systems,context|{'ids':list(dense.index.ids),'vectors':dense.index.vectors,'encoder':dense.encoder,'dense':dense,'ann':ann,'pipe':pipe,'lexical':lex,'selection':selected}
