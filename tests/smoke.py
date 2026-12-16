import csv
import hashlib
import tempfile
from pathlib import Path
import numpy as np
from src.data import write_jsonl
from src.embeddings import normalize
from src.inverted_index import tokenize
from experiments.baseline import load_config
from reproduce import run
from scripts.pooling import build_pool
from scripts.annotation import export_judgments
from src.bm25 import BM25

class FixtureEncoder:
    def encode(self,texts,query=False):
        x=np.zeros((len(texts),32),dtype=np.float32)
        for i,text in enumerate(texts):
            for token in tokenize(text):
                j=int.from_bytes(hashlib.sha256(token.encode()).digest()[:4],'big')%32; x[i,j]+=1
        return normalize(x)

class FixtureReranker:
    def rerank(self,q,candidates,docs,k):
        terms=set(tokenize(q)); return sorted([(d,float(len(terms&set(tokenize(docs[d]))))) for d,_ in candidates],key=lambda t:(-t[1],t[0]))[:k]


def main():
    with tempfile.TemporaryDirectory() as tmp:
        data=Path(tmp)/'data'; out=Path(tmp)/'results'; data.mkdir()
        topics=['retrieval ranking','model compression','language translation','graph clustering','image classification','data privacy','speech recognition','anomaly detection']
        docs=[{'doc_id':f'd{i:03d}','title':topics[i%8], 'abstract':f'method study example number {i} group {i%8}'} for i in range(96)]
        queries=[{'query_id':f'q{i}','text':t,'type':'fixture','split':'dev' if i<3 else 'test'} for i,t in enumerate(topics)]
        write_jsonl(data/'corpus.jsonl',docs); write_jsonl(data/'queries.jsonl',queries)
        texts={d['doc_id']:d['title']+'\n'+d['abstract'] for d in docs}
        pool=build_pool({'bm25':BM25().fit(texts)},queries,texts)
        assert len(pool)>=80
        with (data/'pool.tsv').open('w',newline='') as f:
            w=csv.DictWriter(f,fieldnames=list(pool[0]),delimiter='\t'); w.writeheader(); w.writerows([row|{'relevance':2 if row['query']==texts[row['doc_id']].splitlines()[0] else 0} for row in pool])
        export_judgments(data/'pool.tsv',data/'qrels_initial.tsv')
        with (data/'qrels.tsv').open('w',newline='') as f:
            w=csv.writer(f,delimiter='\t'); w.writerow(['query_id','doc_id','relevance'])
            for q in queries:
                for d in docs: w.writerow([q['query_id'],d['doc_id'],2 if q['text']==d['title'] else 0])
        cfg=load_config('configs/default.yaml'); cfg.update(data=str(data),output=str(out),min_docs=1,min_queries=1,min_judgments=1,ann={'nlist':4,'nprobe':2,'m':4,'ks':8},ann_probes=[1,2,4],rerank_depths=[5,10],search={'candidate_k':30,'depth':10,'c':60,'alpha':.5})
        result=run(cfg,FixtureEncoder(),FixtureReranker(),compare_encoder=False,fixture=True)
        assert result['metadata']['fixture'] and len(result['test']['table'])==9
        assert len(result['test']['errors'])==5 and len(result['ann_test'])==8
        assert (out/'results.csv').is_file() and (out/'results.json').is_file()
        print('SMOKE PASS: 96 synthetic documents, 8 queries, 9 systems, 8 ANN configurations, 5 error cases; temporary results only')

if __name__=='__main__': main()
