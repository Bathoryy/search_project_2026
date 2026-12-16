from time import perf_counter
from pathlib import Path
from src.ann.cache import fit_cached
import numpy as np
from src.ann.flat import Flat
from src.ann.ivf import IVF
from src.ann.pq import PQ
from src.ann.ivfpq import IVFPQ


def run(cfg,context,queries):
    ids,x=context['ids'],context['vectors']; qv=context['encoder'].encode([q['text'] for q in queries],query=True); p=cfg['ann']; seed=cfg['seed']; k=min(10,len(ids))
    models={'flat':Flat(),'ivf':IVF(p['nlist'],p['nprobe'],seed),'pq':PQ(p['m'],p['ks'],seed),'ivfpq':IVFPQ(**p,seed=seed)}
    builds={}
    for name,model in models.items():
        if name=='flat':
            t=perf_counter(); model.fit(ids,x); builds[name]=perf_counter()-t
        else:
            params={'kind':name,'seed':seed}|({'nlist':p['nlist']} if name in ('ivf','ivfpq') else {})|({'m':p['m'],'ks':p['ks']} if name in ('pq','ivfpq') else {})
            model,builds[name]=fit_cached(model,ids,x,Path(cfg['data'])/'cache'/'ann',params)
    truth=[{d for d,_ in models['flat'].search(q,k)} for q in qv]; rows=[]
    for name,model in models.items():
        probes=[v for v in cfg['ann_probes'] if v<=p['nlist']] if name in ('ivf','ivfpq') else [None]
        for nprobe in probes:
            kw={} if nprobe is None else {'nprobe':nprobe}; model.search(qv[0],k,**kw); latency=[]; recall=[]; work=[]
            for q,expected in zip(qv,truth):
                t=perf_counter(); got=model.search(q,k,**kw); latency.append((perf_counter()-t)*1000)
                recall.append(len(expected & {d for d,_ in got})/k); work.append(model.work)
            rows.append({'index':name,'nprobe':nprobe,'ann_recall@10':float(np.mean(recall)),'work_vectors':float(np.mean(work)),'work_fraction':float(np.mean(work)/len(ids)),'index_array_bytes':model.memory_bytes,'build_seconds':builds[name],'p50_ms':float(np.median(latency)),'p95_ms':float(np.percentile(latency,95))})
    return rows
