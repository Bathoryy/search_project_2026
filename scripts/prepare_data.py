import argparse
import hashlib
import heapq
import json
from pathlib import Path
from src.data import write_jsonl


def prepare(snapshot,output,size=500000,seed=20260605,scale_size=None):
    if size<1: raise ValueError('Positive size required')
    heap=[]; seen=set(); checksum=hashlib.sha256(); limit=max(size,scale_size or size)
    with open(snapshot,'rb') as f:
        for line in f:
            checksum.update(line)
            if not line.strip(): continue
            row=json.loads(line); d=str(row['id'])
            if d in seen: continue
            seen.add(d)
            cats=row.get('categories','').split()
            if not set(cats)&{'cs.LG','cs.CL','cs.IR','cs.AI','cs.CV','cs.NE','stat.ML','cs.RO','cs.SD','cs.MM'}: continue
            if not row.get('title','').strip() or not row.get('abstract','').strip(): continue
            versions=row.get('versions',[])
            if not versions: continue
            from email.utils import parsedate_to_datetime
            year=parsedate_to_datetime(versions[0]['created']).year
            if not 2010<=year<=2025: continue
            priority=int.from_bytes(hashlib.sha256(f'{seed}:{d}'.encode()).digest(),'big')
            item=(-priority,d,{'doc_id':d,'title':' '.join(row['title'].split()),'abstract':' '.join(row['abstract'].split()),'authors':row.get('authors',''),'categories':cats,'year':year,'url':f'https://arxiv.org/abs/{d}'})
            if len(heap)<limit: heapq.heappush(heap,item)
            elif item>heap[0]: heapq.heapreplace(heap,item)
    if len(heap)<size: raise ValueError(f'Only {len(heap)} eligible documents')
    output=Path(output); ordered=sorted(heap,reverse=True)
    write_jsonl(output,sorted((x[2] for x in ordered[:size]),key=lambda r:r['doc_id']))
    if scale_size:
        write_jsonl(output.parent/'scale_corpus.jsonl',(x[2] for x in ordered))
    output.with_suffix('.manifest.json').write_text(json.dumps({'snapshot_sha256':checksum.hexdigest(),'corpus_sha256':hashlib.sha256(output.read_bytes()).hexdigest(),'size':size,'seed':seed,'scale_size':len(ordered) if scale_size else None},indent=2))


if __name__=='__main__':
    p=argparse.ArgumentParser(); p.add_argument('snapshot'); p.add_argument('--output',default='data/corpus.jsonl'); p.add_argument('--size',type=int,default=500000); a=p.parse_args(); prepare(a.snapshot,a.output,a.size)
