import csv
import gc
import hashlib
import json
import random
from pathlib import Path
from experiments.baseline import build_baseline, save_json
from experiments.retrieval import build_systems
from scripts.annotation import export_judgments
from scripts.judge import annotate, RULE
from scripts.pooling import build_pool
from scripts.prepare_data import prepare
from src.data import load_data, load_qrels, read_jsonl, write_jsonl, validate
from src.evaluation import evaluate, summarize


def release():
    gc.collect()
    try:
        import torch
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except ImportError:
        pass


def save_pool(rows, path):
    with Path(path).open('w', encoding='utf-8', newline='') as f:
        w = csv.DictWriter(f, fieldnames=['query_id','doc_id','query','document','relevance'], delimiter='\t')
        w.writeheader()
        w.writerows(rows)


def ensure_corpus(cfg, snapshot=None):
    root = Path(cfg['data'])
    root.mkdir(parents=True, exist_ok=True)
    path = root/'corpus.jsonl'
    if path.exists() and (not cfg.get('scale_size') or (root/'scale_corpus.jsonl').exists() or not path.with_suffix('.manifest.json').exists()):
        if snapshot:
            manifest = path.with_suffix('.manifest.json')
            if not manifest.exists():
                raise ValueError('Existing corpus has no snapshot manifest')
            checksum = hashlib.sha256()
            with open(snapshot, 'rb') as f:
                for block in iter(lambda: f.read(1024*1024), b''):
                    checksum.update(block)
            if checksum.hexdigest() != json.loads(manifest.read_text())['snapshot_sha256']:
                raise ValueError('Snapshot changed; use a new data directory')
        return
    snapshot = snapshot or cfg.get('snapshot')
    if not snapshot:
        import kagglehub
        folder = Path(kagglehub.dataset_download('Cornell-University/arxiv'))
        snapshot = next(folder.rglob('arxiv-metadata-oai-snapshot.json'))
    prepare(snapshot, path, cfg['corpus_size'], cfg['seed'], scale_size=cfg.get('scale_size'))


def initial_pool(base, queries, docs, cfg):
    rows = build_pool({'bm25': base}, queries, docs, depth=cfg['pool_depth'], seed=cfg['seed'])
    groups = {q['query_id']: set() for q in queries}
    for row in rows:
        groups[row['query_id']].add(row['doc_id'])
    for q in queries:
        qid = q['query_id']
        missing = cfg['min_judgments'] - len(groups[qid])
        if missing > 0:
            rng = random.Random(f'{cfg["seed"]}:{qid}')
            for d in rng.sample(sorted(set(docs)-groups[qid]), missing):
                rows.append({'query_id': qid, 'doc_id': d, 'query': q['text'], 'document': docs[d], 'relevance': ''})
    random.Random(cfg['seed']).shuffle(rows)
    return rows


def auto(cfg, snapshot=None, judge_factory=None, fixture=False):
    root, out = Path(cfg['data']), Path(cfg['output'])
    import numpy as np
    random.seed(cfg['seed'])
    np.random.seed(cfg['seed'])
    try:
        import torch
        torch.manual_seed(cfg['seed'])
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(cfg['seed'])
    except ImportError:
        pass
    print('Preparing corpus and queries', flush=True)
    ensure_corpus(cfg, snapshot)
    if not (root/'queries.jsonl').exists():
        write_jsonl(root/'queries.jsonl', read_jsonl(root/'query_candidates.jsonl'))
    identity = {'corpus_sha256': hashlib.sha256((root/'corpus.jsonl').read_bytes()).hexdigest(), 'queries_sha256': hashlib.sha256((root/'queries.jsonl').read_bytes()).hexdigest(), 'config': {k: v for k,v in cfg.items() if k not in ('data','output','snapshot')}}
    lock = root/'run_manifest.json'
    if lock.exists() and json.loads(lock.read_text()) != identity:
        raise ValueError('Corpus, queries or configuration changed; use a fresh data directory for a new benchmark')
    if not lock.exists() and any((root/name).exists() for name in ('qrels_initial.tsv','qrels.tsv')):
        raise ValueError('Existing judgments lack automatic-run provenance; use reproduce.py for a manually prepared benchmark')
    save_json(lock, identity)
    docs, queries = load_data(root)
    base = build_baseline(cfg, docs)
    kwargs = {} if judge_factory is None else {'judge_factory': judge_factory}
    def label(rows, filename):
        rows = annotate(rows, cfg['judge'], root/'judge_cache.jsonl', **kwargs)
        save_pool(rows, root/f'pool_{filename}.tsv')
        return export_judgments(root/f'pool_{filename}.tsv', root/('qrels_initial.tsv' if filename=='initial' else 'qrels.tsv'))
    if not (root/'qrels_initial.tsv').exists():
        initial = label(initial_pool(base, queries, docs, cfg), 'initial')
        release()
    else:
        initial = load_qrels(root/'qrels_initial.tsv')
    validate(docs, queries, initial, cfg['min_docs'], cfg['min_queries'], cfg['min_judgments'])
    rows, runs, times = evaluate(base, queries, initial, cfg['search']['candidate_k'])
    save_json(out/'baseline_cp2.json', {'metrics': summarize(rows), 'per_query': rows, 'runs': runs, 'latency': times})
    print('CP2 saved; building neural indexes', flush=True)
    systems, context = build_systems(cfg, docs, base)
    if cfg.get('selection') and not fixture and (root/'selection.json').exists() and (root/'qrels.tsv').exists():
        from experiments.selection import restore
        systems,context=restore(cfg,docs,base,context,json.loads((root/'selection.json').read_text()))
        context['tuning']=json.loads((root/'tuning.json').read_text())
        from experiments.retrieval import add_extras
        systems,context=add_extras(cfg,docs,systems,context)
        save_json(out/'selection.json', context['selection'])
    elif cfg.get('selection') and not fixture:
        from experiments.selection import tune
        dev = [q for q in queries if q['split']=='dev']
        def label_dev(rows):
            rows = annotate(rows,cfg['judge'],root/'judge_cache.jsonl',**kwargs)
            release()
            result={}
            for r in rows: result.setdefault(r['query_id'],{})[r['doc_id']]=r['relevance']
            return result
        systems,context,dev_labels=tune(cfg,docs,base,context,dev,{q['query_id']:initial[q['query_id']] for q in dev},label_dev)
        save_json(out/'selection.json', context['selection'])
        save_json(root/'selection.json',context['selection'])
        save_json(root/'tuning.json',context['tuning'])
        from experiments.retrieval import add_extras
        systems,context=add_extras(cfg,docs,systems,context)
        merged=initial|dev_labels
        if not (root/'qrels.tsv').exists():
            label(build_pool(systems,queries,docs,depth=cfg['pool_depth'],seed=cfg['seed'],existing=merged),'final')
            release()
    elif not (root/'qrels.tsv').exists():
        pool = build_pool(systems, queries, docs, depth=cfg['pool_depth'], seed=cfg['seed'], existing=initial)
        merged = {q['query_id']: {} for q in queries}
        for row in pool:
            merged[row['query_id']][row['doc_id']] = row['relevance']
        dev = [q for q in queries if q['split']=='dev']
        extra = {}
        for alpha in cfg['convex_alphas']:
            extra[f'convex_{alpha}'] = context['pipe']([base,context['dense']], fusion='convex', alpha=alpha)
        for depth in cfg['rerank_depths']:
            extra[f'depth_{depth}'] = context['pipe']([base,context['dense']], context['reranker'], depth=depth)
        from src.dense import Dense
        from src.embeddings import Encoder
        extra['alternate'] = Dense(Encoder(**cfg['alternative_encoder'])).fit(docs)
        for row in build_pool(extra, dev, docs, depth=cfg['pool_depth'], seed=cfg['seed'], existing=merged):
            merged[row['query_id']][row['doc_id']] = row['relevance']
        pool = build_pool({}, queries, docs, seed=cfg['seed'], existing=merged)
        del extra
        release()
        label(pool, 'final')
        release()
    save_json(root/'annotation_manifest.json', {'method': 'LLM-generated, not independently human verified', 'judge': cfg['judge'], 'rule': RULE, 'pool_depth': cfg['pool_depth'], 'seed': cfg['seed'], 'initial_pool': 'BM25 and seeded random fillers if fewer than minimum', 'final_pool': 'union of frozen test systems plus sequential dev variants', 'query_origin': 'LLM-proposed query set'})
    if cfg.get('secondary_judge') and not fixture:
        from scripts.audit import audit
        audit(cfg,root,queries,docs,load_qrels(root/'qrels.tsv'),kwargs)
        release()
    print('Benchmark ready; evaluating systems', flush=True)
    from reproduce import run
    return run(cfg, prepared=(systems, context), skip_snapshot=True, fixture=fixture)
