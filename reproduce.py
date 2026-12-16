import argparse
import csv
import json
import hashlib
import importlib.metadata
import os
import platform
import random
from pathlib import Path
os.environ.setdefault('OMP_NUM_THREADS', '4')
os.environ.setdefault('MKL_NUM_THREADS', '4')
import numpy as np
from experiments.baseline import load_config,load_benchmark,build_baseline,save_json
from experiments.retrieval import build_systems
from experiments import ablations,ann,encoders,fusion,reranking,error_analysis
from src.evaluation import evaluate,summarize
from src.statistics import paired_test


def run(cfg,encoder=None,reranker=None,compare_encoder=True,fixture=False,prepared=None,skip_snapshot=False):
    seed=cfg['seed']; random.seed(seed); np.random.seed(seed)
    try:
        import torch
        torch.manual_seed(seed)
        if torch.cuda.is_available(): torch.cuda.manual_seed_all(seed)
    except ImportError: pass
    if cfg.get('snapshot') and not skip_snapshot and not (Path(cfg['data'])/'corpus.jsonl').exists():
        from scripts.prepare_data import prepare
        prepare(cfg['snapshot'],Path(cfg['data'])/'corpus.jsonl',cfg['corpus_size'],seed)
    docs,queries,qrels=load_benchmark(cfg); base=build_baseline(cfg,docs)
    out=Path(cfg['output']); out.mkdir(parents=True,exist_ok=True)
    _,_,initial=load_benchmark(cfg,'qrels_initial.tsv')
    if any(qrels[q].get(d)!=g for q,grades in initial.items() for d,g in grades.items()):
        raise ValueError('Final judgments must retain initial judgments; document and resolve disagreements before rerun')
    initial_rows,initial_runs,initial_times=evaluate(base,queries,initial,cfg['search']['candidate_k'])
    save_json(out/'baseline_cp2_reproduced.json',{'metrics':summarize(initial_rows),'per_query':initial_rows,'runs':initial_runs,'latency':initial_times})
    systems,context=prepared if prepared is not None else build_systems(cfg,docs,base,encoder,reranker)
    if prepared is None and not fixture and cfg.get('selection'):
        from experiments.selection import restore
        root=Path(cfg['data'])
        systems,context=restore(cfg,docs,base,context,json.loads((root/'selection.json').read_text()))
        context['tuning']=json.loads((root/'tuning.json').read_text())
        from experiments.retrieval import add_extras
        systems,context=add_extras(cfg,docs,systems,context)
    results={'initial_baseline':summarize(initial_rows)}; all_rows=[]
    for split in ('dev','test'):
        selected=[q for q in queries if q['split']==split]; per={}; runs={}; table={}
        for obj in (context['encoder'],context['reranker'],context.get('colbert')):
            if hasattr(obj,'cache_enabled'): obj.cache_enabled=False
        for name,system in systems.items():
            per[name],runs[name],times=evaluate(system,selected,qrels,cfg['search']['candidate_k']); table[name]=summarize(per[name])|times
            all_rows.append({'split':split,'system':name,**table[name]})
        for obj in (context['encoder'],context['reranker'],context.get('colbert')):
            if hasattr(obj,'cache_enabled'): obj.cache_enabled=True
        grouped={typ:{name:summarize({q['query_id']:per[name][q['query_id']] for q in selected if q.get('type','unknown')==typ}) for name in systems} for typ in sorted({q.get('type','unknown') for q in selected})}
        results[split]={'table':table,'per_query':per,'runs':runs,'by_type':grouped,'ablations':ablations.run(table),'significance':paired_test(per['bm25'],per['final'],seed=seed)}
        if split=='test': results[split]['errors']=error_analysis.run(selected,qrels,docs,per,runs)
    dev=[q for q in queries if q['split']=='dev']
    if 'tuning' in context:
        results['selection']=context['selection']; results['tuning']=context['tuning']
        results['fusion_dev']=context['tuning']['fusion']
        results['reranking_dev']=context['tuning']['reranking']
        for obj in (context['encoder'],context['reranker']):
            if hasattr(obj,'cache_enabled'): obj.cache_enabled=False
        results['reranking_latency_dev']=reranking.run(cfg,context['lexical'],context,dev,qrels)
        for obj in (context['encoder'],context['reranker']):
            if hasattr(obj,'cache_enabled'): obj.cache_enabled=True
        results['encoder_dev']=context['tuning']['encoders']
    else:
        results['fusion_dev']=fusion.run(cfg,base,context,dev,qrels); results['reranking_dev']=reranking.run(cfg,base,context,dev,qrels)
        if compare_encoder: results['encoder_dev']=encoders.run(cfg,docs,dev,qrels,context['dense'])
    results['ann_test']=ann.run(cfg|{'ann':cfg['ann']|context.get('selection',{}).get('ann',{})},context,[q for q in queries if q['split']=='test'])
    if not fixture and cfg.get('scale_sizes'):
        from experiments.scale import run as scale_run
        results['ann_extended']=scale_run(cfg,context,[q for q in queries if q['split']=='test'])
        save_json(out/'ann_extended.json',results['ann_extended'])
        with (out/'ann_extended.csv').open('w',newline='',encoding='utf-8') as f:
            keys=list(dict.fromkeys(k for r in results['ann_extended'] for k in r)); w=csv.DictWriter(f,fieldnames=keys); w.writeheader(); w.writerows(results['ann_extended'])
    audit=out/'judge_audit.json'
    if audit.exists(): results['judge_audit']=json.loads(audit.read_text())
    versions={}
    for pkg in ('numpy','scikit-learn','torch','sentence-transformers','PyYAML','transformers','huggingface-hub','kagglehub','reportlab'):
        try: versions[pkg]=importlib.metadata.version(pkg)
        except importlib.metadata.PackageNotFoundError: pass
    results['metadata']={'fixture':fixture,'config':cfg,'versions':versions,'platform':platform.platform(),'cpu_count':os.cpu_count(),'latency_protocol':'warm-up query, neural score and query-vector caches disabled for timed retrieval; dev tuning latency is cached and not comparable','document_count':len(docs),'query_count':len(queries),'sha256':{f:hashlib.sha256((Path(cfg['data'])/f).read_bytes()).hexdigest() for f in ('corpus.jsonl','queries.jsonl','qrels.tsv')}}
    results['metadata']['judgments']={'initial':sum(map(len,initial.values())), 'final':sum(map(len,qrels.values())), 'queries_without_positive':sum(not any(g>0 for g in grades.values()) for grades in qrels.values())}
    try:
        import torch
        results['metadata']['gpu']=torch.cuda.get_device_name(0) if torch.cuda.is_available() else None
    except ImportError:
        results['metadata']['gpu']=None
    save_json(out/'results.json',results)
    with (out/'results.csv').open('w',newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f,fieldnames=list(all_rows[0])); w.writeheader(); w.writerows(all_rows)
    return results


if __name__=='__main__':
    p=argparse.ArgumentParser(); p.add_argument('--config',default='configs/default.yaml'); p.add_argument('--skip-alternative',action='store_true'); a=p.parse_args()
    cfg=load_config(a.config); result=run(cfg,compare_encoder=not a.skip_alternative); print(result['test']['table'])
