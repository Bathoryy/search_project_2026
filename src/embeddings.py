import numpy as np


def normalize(x):
    x=np.asarray(x,dtype=np.float32)
    if not np.isfinite(x).all(): raise ValueError('Nonfinite vectors')
    return x/np.maximum(np.linalg.norm(x,axis=-1,keepdims=True),1e-12)


class Encoder:
    def __init__(self,model_name,revision=None,device='cpu',batch_size=64):
        from sentence_transformers import SentenceTransformer
        self.name=model_name; self.batch_size=batch_size; self.identity={"model":model_name,"revision":revision}; self.query_cache={}; self.cache_enabled=True
        self.model=SentenceTransformer(model_name,revision=revision,device=device)

    def encode(self,texts,query=False):
        if query and self.cache_enabled and all(t in self.query_cache for t in texts): return np.stack([self.query_cache[t] for t in texts])
        prefix=('query: ' if query else 'passage: ') if 'e5-' in self.name else ''
        if 'bge-' in self.name and query: prefix='Represent this sentence for searching relevant passages: '
        x = normalize(self.model.encode([prefix+t for t in texts],batch_size=self.batch_size,convert_to_numpy=True,show_progress_bar=False))
        if query and self.cache_enabled: self.query_cache.update(zip(texts,x))
        return x
