import random
from collections import Counter
from pathlib import Path
from sklearn.metrics import cohen_kappa_score
from scripts.judge import annotate
from experiments.baseline import save_json


def audit(cfg,root,queries,docs,qrels,kwargs=None):
    rng=random.Random(cfg['seed']); rows=[]; primary=[]
    for q in queries:
        qid=q['query_id']; ids=sorted(qrels[qid]); n=max(1,round(len(ids)*cfg['judge_audit_fraction']))
        for d in rng.sample(ids,n):
            rows.append({'query_id':qid,'doc_id':d,'query':q['text'],'document':docs[d],'relevance':''}); primary.append(qrels[qid][d])
    second=annotate(rows,cfg['secondary_judge'],Path(root)/'judge_audit_cache.jsonl',**(kwargs or {}))
    values=[r['relevance'] for r in second]; k=cohen_kappa_score(primary,values,weights='quadratic')
    import math
    result={'sample_size':len(values),'agreement':sum(a==b for a,b in zip(primary,values))/len(values),'quadratic_kappa':float(k) if math.isfinite(k) else None,'confusion':{f'{a}:{b}':n for (a,b),n in Counter(zip(primary,values)).items()},'pairs':[{'query_id':r['query_id'],'doc_id':r['doc_id'],'primary':a,'secondary':b} for r,a,b in zip(rows,primary,values)]}
    save_json(Path(cfg['output'])/'judge_audit.json',result)
    return result
