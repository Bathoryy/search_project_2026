import numpy as np

def paired_test(baseline, final, n=10000, seed=20260605):
    if baseline.keys() != final.keys():
        raise ValueError('Query sets differ')
    if not baseline: raise ValueError('Empty query set')
    delta = np.array([final[q]['ndcg@10']-baseline[q]['ndcg@10'] for q in sorted(baseline)])
    rng = np.random.default_rng(seed)
    observed = delta.mean()
    permuted = (rng.choice([-1,1], size=(n,len(delta)))*delta).mean(axis=1)
    boot = rng.choice(delta, size=(n,len(delta)), replace=True).mean(axis=1)
    return {'delta': float(observed), 'p_value': float((1+(abs(permuted)>=abs(observed)-1e-12).sum())/(n+1)), 'ci95': np.quantile(boot,[.025,.975]).tolist()}
