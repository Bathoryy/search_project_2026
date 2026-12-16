import argparse
import csv
import random
from pathlib import Path
from src.data import load_data,load_qrels
from experiments.baseline import load_config,build_baseline
from experiments.retrieval import build_systems


def build_pool(retrievers,queries,docs,depth=10,seed=20260605,existing=None):
    rows=[]; existing=existing or {}
    for q in queries:
        qid=q['query_id']; ids=set(existing.get(qid,{}))
        for retriever in retrievers.values(): ids.update(d for d,_ in retriever.search(q['text'],depth))
        for d in sorted(ids): rows.append({'query_id':qid,'doc_id':d,'query':q['text'],'document':docs[d],'relevance':existing.get(qid,{}).get(d,'')})
    random.Random(seed).shuffle(rows); return rows


def main():
    p=argparse.ArgumentParser(); p.add_argument('--config',default='configs/default.yaml'); p.add_argument('--stage',choices=['baseline','neural'],default='baseline'); p.add_argument('--output',default='data/pool.tsv'); p.add_argument('--existing'); a=p.parse_args()
    cfg=load_config(a.config); docs,queries=load_data(cfg['data']); base=build_baseline(cfg,docs)
    existing=load_qrels(a.existing) if a.existing else None
    if a.stage=='neural':
        from src.data import validate
        if not existing: p.error('Provide reviewed baseline judgments via --existing')
        validate(docs,queries,existing,cfg['min_docs'],cfg['min_queries'],cfg['min_judgments'])
        if not (Path(cfg['output'])/'baseline_cp2.json').exists(): p.error('Run baseline checkpoint before neural pooling')
        systems,context=build_systems(cfg,docs,base)
        rows=build_pool(systems,queries,docs,seed=cfg['seed'],existing=existing)
        merged={q['query_id']:{} for q in queries}
        for row in rows: merged[row['query_id']][row['doc_id']]=row['relevance']
        dev=[q for q in queries if q['split']=='dev']
        from src.dense import Dense
        from src.embeddings import Encoder
        extra={'alternate':Dense(Encoder(**cfg['alternative_encoder'])).fit(docs)}
        for alpha in cfg['convex_alphas']:
            extra[f'convex_{alpha}']=context['pipe']([base,context['dense']],fusion='convex',alpha=alpha)
        for depth in cfg['rerank_depths']:
            extra[f'depth_{depth}']=context['pipe']([base,context['dense']],context['reranker'],depth=depth)
        for row in build_pool(extra,dev,docs,seed=cfg['seed'],existing=merged):
            merged[row['query_id']][row['doc_id']]=row['relevance']
        existing=merged
        systems={} 
    else: systems={'bm25':base}
    rows=build_pool(systems,queries,docs,seed=cfg['seed'],existing=existing)
    with open(a.output,'w',encoding='utf-8',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=['query_id','doc_id','query','document','relevance'],delimiter='\t'); writer.writeheader(); writer.writerows(rows)
    print(f'{len(rows)} pairs')

if __name__=='__main__': main()
