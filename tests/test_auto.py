import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
from src.data import write_jsonl, load_qrels
from scripts.judge import annotate
from scripts.auto import auto
from experiments.baseline import load_config
from experiments.retrieval import build_systems
from tests.smoke import FixtureEncoder, FixtureReranker


class Judge:
    calls = 0

    def __init__(self, **kwargs):
        pass

    def score(self, rows):
        Judge.calls += len(rows)
        return [{'relevance': 2 if row['query'] == row['document'].splitlines()[0] else 0} for row in rows]


class TestAuto(unittest.TestCase):
    def test_cache(self):
        rows = [{'query_id':'q','doc_id':'d','query':'topic','document':'topic\ntext','relevance':''}]
        with tempfile.TemporaryDirectory() as tmp:
            cache = Path(tmp)/'cache.jsonl'
            settings = {'batch_size':1}
            before = Judge.calls
            self.assertEqual(annotate(rows, settings, cache, Judge)[0]['relevance'], 2)
            self.assertEqual(annotate(rows, settings, cache, Judge)[0]['relevance'], 2)
            self.assertEqual(Judge.calls, before+1)

    def test_auto(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)/'data'
            root.mkdir()
            out = Path(tmp)/'results'
            topics = ['retrieval ranking','model compression','language translation','graph clustering','image classification','data privacy','speech recognition','anomaly detection']
            write_jsonl(root/'corpus.jsonl', [{'doc_id':f'd{i:03d}','title':topics[i%8], 'abstract':f'method study example number {i} group {i%8}'} for i in range(96)])
            write_jsonl(root/'query_candidates.jsonl', [{'query_id':f'q{i}','text':t,'type':'fixture','split':'dev' if i<3 else 'test'} for i,t in enumerate(topics)])
            cfg = load_config('configs/default.yaml')
            cfg.update(data=str(root),output=str(out),min_docs=1,min_queries=1,min_judgments=10,ann={'nlist':4,'nprobe':2,'m':4,'ks':8},ann_probes=[1,2,4],rerank_depths=[5,10],search={'candidate_k':30,'depth':10,'c':60,'alpha':.5})
            def fixture_build(c,d,b):
                return build_systems(c,d,b,FixtureEncoder(),FixtureReranker())
            with patch('scripts.auto.build_systems', fixture_build), patch('src.embeddings.Encoder', lambda **kw: FixtureEncoder()), patch('experiments.encoders.Encoder', lambda **kw: FixtureEncoder()):
                result = auto(cfg, judge_factory=Judge, fixture=True)
                self.assertEqual(len(result['test']['table']), 9)
                self.assertEqual(len(result['test']['errors']), 5)
                self.assertTrue((out/'baseline_cp2.json').exists())
                initial = load_qrels(root/'qrels_initial.tsv')
                final = load_qrels(root/'qrels.tsv')
                self.assertTrue(all(final[q][d] == g for q, docs in initial.items() for d,g in docs.items()))
                before = Judge.calls
                auto(cfg, judge_factory=Judge, fixture=True)
                self.assertEqual(Judge.calls, before)
                cfg['pool_depth'] = 11
                with self.assertRaises(ValueError):
                    auto(cfg, judge_factory=Judge, fixture=True)
