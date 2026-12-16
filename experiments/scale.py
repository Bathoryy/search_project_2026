from pathlib import Path
from time import perf_counter
import numpy as np
from src.data import read_jsonl
from src.cache import vectors_for
from src.ann.flat import Flat
from src.ann.ivf import IVF
from src.ann.pq import PQ
from src.ann.ivfpq import IVFPQ
from src.ann.cache import fit_cached


def measure(model, qv, truth, k, nprobe=None):
    kw={} if nprobe is None else {'nprobe':nprobe}
    model.search(qv[0],k,**kw)
    recall=[]; elapsed=[]; work=[]
    for q,expected in zip(qv,truth):
        start=perf_counter(); got=model.search(q,k,**kw); elapsed.append((perf_counter()-start)*1000)
        recall.append(len(expected & {d for d,_ in got})/k); work.append(model.work)
    return {'ann_recall@10':float(np.mean(recall)),'work_vectors':float(np.mean(work)),'work_fraction':float(np.mean(work)/len(model.ids)),'index_array_bytes':model.memory_bytes,'p50_ms':float(np.median(elapsed)),'p95_ms':float(np.percentile(elapsed,95))}


def run(cfg,context,queries,fixture=False):
    ids,x=context['ids'],context['vectors']; qv=context['encoder'].encode([q['text'] for q in queries],query=True)
    p=cfg['ann'] | context.get('selection',{}).get('ann',{}); seed=cfg['seed']; k=min(10,len(ids))
    rows=[]
    def evaluate_set(ids,x,specs,study):
        flat=Flat().fit(ids,x); truth=[{d for d,_ in flat.search(q,k)} for q in qv]
        for name,params in specs:
            if name=='flat': model=flat
            elif name=='ivf': model=IVF(params['nlist'],params['nprobe'],seed)
            elif name=='pq': model=PQ(params['m'],params['ks'],seed)
            else: model=IVFPQ(**params,seed=seed)
            print(f'ANN {study}: {name} {len(ids)} {params}',flush=True)
            start=perf_counter()
            if name!='flat':
                model,build=fit_cached(model,ids,x,Path(cfg['data'])/'cache'/'ann',{'kind':name,'seed':seed,**{k:v for k,v in params.items() if k!='nprobe'}})
            else: build=perf_counter()-start
            probes=[None] if name not in ('ivf','ivfpq') else [n for n in cfg['ann_probes'] if n<=params['nlist']]
            for n in probes:
                rows.append({'study':study,'documents':len(ids),'index':name,**params,'nprobe':n,'build_seconds':build,**measure(model,qv,truth,k,n)})
    valid_n=[v for v in cfg['ann_nlists'] if v<=len(ids)]
    if fixture: valid_n=[p['nlist']]
    evaluate_set(ids,x,[('ivf',{'nlist':n,'nprobe':min(p['nprobe'],n)}) for n in valid_n],'nlist')
    ms=[m for m in cfg['pq_m'] if x.shape[1]%m==0]; ks=[s for s in cfg['pq_ks'] if s<=len(ids)]
    if fixture: ms=[p['m']]; ks=[p['ks']]
    grid=sorted(set([(m,p['ks']) for m in ms]+[(p['m'],s) for s in ks]))
    evaluate_set(ids,x,[('pq',{'m':m,'ks':s}) for m,s in grid]+[('ivfpq',p|{'m':m,'ks':s}) for m,s in grid if (m,s)!=(p['m'],p['ks'])],'compression')
    scale_path=Path(cfg['data'])/'scale_corpus.jsonl'
    if scale_path.exists() and not fixture:
        data=read_jsonl(scale_path); sids=[r['doc_id'] for r in data]; docs={r['doc_id']:r['title']+'\n'+r['abstract'] for r in data}; del data
        sv=vectors_for(context['encoder'],sids,docs,Path(cfg['data'])/'cache')
    else:
        rng=np.random.default_rng(seed); order=rng.permutation(len(ids)); sids=[ids[i] for i in order]; sv=x[order]
    sizes=sorted(set([min(n,len(sids)) for n in cfg['scale_sizes'] if min(n,len(sids))>=max(p['nlist'],p['ks'],k)]+[len(sids)]))
    for size in sizes:
        params=p|{'nlist':min(p['nlist'],size),'nprobe':min(p['nprobe'],size),'ks':min(p['ks'],size)}
        evaluate_set(sids[:size],sv[:size],[('flat',{}),('ivf',{'nlist':params['nlist'],'nprobe':params['nprobe']}),('pq',{'m':params['m'],'ks':params['ks']}),('ivfpq',params)],'scaling')
    return rows
