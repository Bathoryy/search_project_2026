import argparse
import json
from pathlib import Path
import yaml
from src.data import load_data,load_qrels,validate
from src.bm25 import BM25
from src.evaluation import evaluate,summarize


def load_config(path):
    with open(path,encoding='utf-8') as f: return yaml.safe_load(f)


def build_baseline(cfg,docs): return BM25(**cfg['bm25']).fit(docs)


def load_benchmark(cfg,qrels_name='qrels.tsv'):
    docs,queries=load_data(cfg['data']); qrels=load_qrels(Path(cfg['data'])/qrels_name)
    validate(docs,queries,qrels,cfg['min_docs'],cfg['min_queries'],cfg['min_judgments']); return docs,queries,qrels


def save_json(path,value):
    p=Path(path); p.parent.mkdir(parents=True,exist_ok=True); p.write_text(json.dumps(value,ensure_ascii=False,indent=2),encoding='utf-8')


def main():
    p=argparse.ArgumentParser(); p.add_argument('--config',default='configs/default.yaml'); p.add_argument('--qrels',default='qrels_initial.tsv'); a=p.parse_args(); cfg=load_config(a.config)
    docs,queries,qrels=load_benchmark(cfg,a.qrels); rows,runs,times=evaluate(build_baseline(cfg,docs),queries,qrels,cfg['search']['candidate_k'])
    save_json(Path(cfg['output'])/'baseline_cp2.json',{'metrics':summarize(rows),'per_query':rows,'runs':runs,'latency':times,'qrels':a.qrels}); print(summarize(rows))

if __name__=='__main__': main()
