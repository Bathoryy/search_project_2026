import numpy as np
import sqlite3
from pathlib import Path
from .cache import digest
from .inverted_index import rank


class Reranker:
    def __init__(self,model_name,revision=None,device='cpu',batch_size=32,cache_path=None):
        from sentence_transformers import CrossEncoder
        self.model=CrossEncoder(model_name,revision=revision,device=device); self.batch_size=batch_size
        self.identity=[model_name,revision]
        self.cache_enabled=True
        self.db=None
        if cache_path:
            Path(cache_path).parent.mkdir(parents=True,exist_ok=True)
            self.db=sqlite3.connect(cache_path)
            self.db.execute("CREATE TABLE IF NOT EXISTS scores (key TEXT PRIMARY KEY, score REAL NOT NULL)")

    def rerank(self,query,candidates,documents,k=100):
        if not candidates: return []
        ids=list(dict.fromkeys(d for d,_ in candidates))
        keys={d:digest([self.identity,query,d,documents[d]]) for d in ids}
        values={}
        if self.db is not None and self.cache_enabled:
            for d in ids:
                row=self.db.execute('SELECT score FROM scores WHERE key=?',(keys[d],)).fetchone()
                if row is not None: values[d]=row[0]
        missing=[d for d in ids if d not in values]
        if missing:
            scores=np.asarray(self.model.predict([(query,documents[d]) for d in missing],batch_size=self.batch_size,show_progress_bar=False)).reshape(-1)
            if len(scores)!=len(missing) or not np.isfinite(scores).all(): raise ValueError('Expected finite scores')
            values.update(zip(missing,map(float,scores)))
            if self.db is not None and self.cache_enabled:
                self.db.executemany('INSERT OR REPLACE INTO scores VALUES (?,?)',[(keys[d],values[d]) for d in missing]); self.db.commit()
        scores=np.array([values[d] for d in ids])
        if len(scores)!=len(ids) or not np.isfinite(scores).all(): raise ValueError('Expected one finite score per pair')
        return rank(dict(zip(ids,map(float,scores))),k)
