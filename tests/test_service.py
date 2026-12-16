import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
from src.service import TEST, EXTRA, DEFAULT, Service
from tests.smoke import FixtureEncoder, FixtureReranker
from experiments.retrieval import make_systems
from src.bm25 import BM25

class TestService(unittest.TestCase):
    def test_routes(self):
        r=json.loads(Path('results/results.json').read_text(encoding='utf8'))
        self.assertEqual(set(TEST),set(r['test']['runs']))
        self.assertEqual(DEFAULT,'hybrid_ce')
        docs={str(i):f"article {i}\nsearch graph topic {i%4}" for i in range(96)}
        sel=r['selection']|{'ann':dict(nlist=4,nprobe=2,m=4,ks=8)}
        cfg=r['metadata']['config']
        with tempfile.TemporaryDirectory() as cache, patch('src.service.Encoder',return_value=FixtureEncoder()), \
             patch('src.service.Reranker',return_value=FixtureReranker()), \
             patch('src.service.ColBERT',return_value=FixtureReranker()), patch('src.service.SPLADE') as splade:
            sparse=BM25().fit(docs)
            splade.return_value.fit.return_value=sparse
            s=Service(docs,cfg,sel,'cpu',cache)
            ref,pipe=make_systems(cfg,docs,s['bm25'],s['dense'],s['ivfpq'],s.ce,s['bm25_tuned'],sel['search'])
            ref.update(splade=sparse,splade_dense=pipe([sparse,s['dense']],fusion='rrf'),
                       hybrid_colbert=pipe([s['bm25_tuned'],s['dense']],s.colbert))
            for name in TEST:
                with self.subTest(name=name):
                    self.assertEqual(s[name].search('search 1',15),ref[name].search('search 1',15))
            for name in EXTRA:
                self.assertEqual(len(s[name].search('graph',5)),5)
