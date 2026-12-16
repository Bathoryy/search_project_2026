import hashlib
import json
from pathlib import Path
import numpy as np


def digest(value):
    return hashlib.sha256(json.dumps(value, ensure_ascii=False, sort_keys=True).encode()).hexdigest()


def vectors_for(encoder, ids, docs, cache_dir=None):
    if cache_dir is None or not hasattr(encoder, 'identity'):
        return encoder.encode([docs[d] for d in ids])
    h = hashlib.sha256(digest(encoder.identity).encode())
    for d in ids:
        h.update(digest([d, docs[d]]).encode())
    root = Path(cache_dir)
    root.mkdir(parents=True, exist_ok=True)
    path = root / (h.hexdigest() + '.npy')
    if path.exists():
        x = np.load(path, allow_pickle=False)
        if len(x) != len(ids):
            raise ValueError('Invalid vector cache')
        return x
    chunks=[]
    for i in range(0,len(ids),2048):
        part=root/(h.hexdigest()+f'.{i}.part.npy')
        if part.exists(): values=np.load(part,allow_pickle=False)
        else:
            values=encoder.encode([docs[d] for d in ids[i:i+2048]])
            with part.with_suffix('.tmp').open('wb') as f: np.save(f,values,allow_pickle=False)
            part.with_suffix('.tmp').replace(part)
        chunks.append(values)
        if i%10240==0: print(f'Encoded {min(i+2048,len(ids))}/{len(ids)}',flush=True)
    x = np.concatenate(chunks)
    with path.with_suffix('.tmp').open('wb') as f:
        np.save(f, x, allow_pickle=False)
    path.with_suffix('.tmp').replace(path)
    for part in root.glob(h.hexdigest()+'.*.part.npy'): part.unlink()
    return x
