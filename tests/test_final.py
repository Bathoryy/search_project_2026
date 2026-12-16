import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
import numpy as np
from src.data import write_jsonl,read_jsonl
from src.cache import vectors_for
from src.ann.cache import fit_cached
from src.ann.ivfpq import IVFPQ
from src.splade import sparse_scores
from src.colbert import maxsim
from src.bm25 import BM25,WeightedBM25
from src.pipeline import Pipeline
from scripts.prepare_data import prepare
from experiments.baseline import load_config
from experiments.retrieval import build_systems
from scripts.auto import auto
from tests.smoke import FixtureEncoder,FixtureReranker
from tests.test_auto import Judge


class TestFinal(unittest.TestCase):
    def test_queries(self):
        rows=read_jsonl('data/query_candidates.jsonl')
        self.assertEqual(len(rows),150)
        self.assertEqual(len({q['text'] for q in rows}),150)
        self.assertEqual(sum(q['split']=='dev' for q in rows),50)
        self.assertEqual(len({q['type'] for q in rows}),6)

    def test_scale_sample(self):
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp); src=p/'snapshot.json'
            rows=[{'id':str(i),'title':f'title {i}','abstract':'abstract','categories':'cs.LG','versions':[{'created':'Mon, 1 Jan 2024 00:00:00 GMT'}]} for i in range(12)]
            write_jsonl(src,rows); prepare(src,p/'corpus.jsonl',5,scale_size=20)
            main={r['doc_id'] for r in read_jsonl(p/'corpus.jsonl')}; scale=read_jsonl(p/'scale_corpus.jsonl')
            self.assertEqual(len(scale),12); self.assertEqual(main,{r['doc_id'] for r in scale[:5]})

    def test_cache(self):
        with tempfile.TemporaryDirectory() as tmp:
            x=np.random.default_rng(42).normal(size=(32,8)).astype(np.float32); ids=[str(i) for i in range(len(x))]; p={'nlist':4,'nprobe':2,'m':2,'ks':4}
            a,t=fit_cached(IVFPQ(**p),ids,x,tmp,p); b,s=fit_cached(IVFPQ(**p),ids,x,tmp,p)
            self.assertEqual(a.search(x[0],10),b.search(x[0],10)); self.assertEqual(t,s)
            class E(FixtureEncoder):
                identity={'name':'fixture'}
            docs={'d':'example','e':'another example'}; enc=E(); v=vectors_for(enc,sorted(docs),docs,tmp)
            with patch.object(enc,'encode',side_effect=AssertionError('cache miss')):
                np.testing.assert_array_equal(v,vectors_for(enc,sorted(docs),docs,tmp))

    def test_sparse_and_late(self):
        postings={1:(np.array([0,2]),np.array([1.,2.])),3:(np.array([0,1]),np.array([3.,1.]))}
        np.testing.assert_allclose(sparse_scores(postings,[1,3],[2.,4.],3),[14.,4.,4.])
        self.assertAlmostEqual(maxsim(np.eye(2),np.array([[1.,0.],[0.,1.]])),2.)

    def test_adaptive(self):
        docs={'a':'rare term\nexample','b':'common\ncommon example','c':'common\nmore words'}
        base=BM25().fit(docs); titles=BM25().fit({d:t.splitlines()[0] for d,t in docs.items()}); weighted=WeightedBM25(base,titles,1.2,.75,1.)
        self.assertEqual(weighted.search('rare')[0][0],'a')
        self.assertEqual(Pipeline([weighted,base],docs,fusion='adaptive').search('rare')[0][0],'a')

    def test_full_path(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)/'data'; root.mkdir(); out=Path(tmp)/'results'
            topics=['retrieval ranking','model compression','language translation','graph clustering','image classification','data privacy','speech recognition','anomaly detection']
            docs=[{'doc_id':f'd{i:03d}','title':topics[i%8],'abstract':f'method study example number {i} group {i%8}'} for i in range(96)]
            write_jsonl(root/'corpus.jsonl',docs); write_jsonl(root/'query_candidates.jsonl',[{'query_id':f'q{i}','text':t,'type':'fixture','split':'dev' if i<3 else 'test'} for i,t in enumerate(topics)])
            cfg=load_config('configs/default.yaml'); cfg.update(data=str(root),output=str(out),min_docs=1,min_queries=1,min_judgments=10,ann={'nlist':4,'nprobe':2,'m':4,'ks':8},ann_probes=[1,2,4],ann_nlists=[2,4],pq_m=[2,4],pq_ks=[4,8],scale_sizes=[32,64,96],rerank_depths=[5,10],search={'candidate_k':30,'depth':10,'c':60,'alpha':.5})
            def fixture_build(c,d,b): return build_systems(c,d,b,FixtureEncoder(),FixtureReranker())
            def fixture_extras(c,d,s,x):
                s['splade']=s['bm25']; s['splade_dense']=s['hybrid']; s['hybrid_colbert']=s['hybrid_ce']; return s,x
            with patch('scripts.auto.build_systems',fixture_build),patch('experiments.selection.Encoder',lambda **kw:FixtureEncoder()),patch('experiments.retrieval.add_extras',fixture_extras):
                result=auto(cfg,judge_factory=Judge,fixture=False)
                self.assertIn('selection',result); self.assertIn('ann_extended',result); self.assertIn('judge_audit',result)
                self.assertEqual(len(result['tuning']['encoders']),3)
                self.assertEqual(len(result['test']['errors']),5)
                self.assertIn('hybrid_colbert',result['test']['table'])
                self.assertTrue((out/'ann_extended.csv').exists())
                self.assertTrue((root/'selection.json').exists())
                before=Judge.calls
                result2=auto(cfg,judge_factory=Judge,fixture=False)
                self.assertEqual(Judge.calls,before); self.assertEqual(result['selection'],result2['selection'])
                self.assertEqual(result['test']['per_query'],result2['test']['per_query'])
                result['metadata']['fixture']=True
                from report.pdf import create
                create(result,out/'report.pdf'); self.assertTrue((out/'report.pdf').exists())
                from report.generate import generate
                generate(result,out/'report.md'); self.assertTrue((out/'report.md').exists())
                import os
                if os.environ.get('SAVE_TEST_REPORT'):
                    import shutil
                    shutil.copy2(out/'report.pdf',os.environ['SAVE_TEST_REPORT'])
