import json
import csv
from pathlib import Path


def read_jsonl(path):
    with open(path, encoding='utf-8') as f:
        return [json.loads(line) for line in f if line.strip()]


def load_data(root):
    root = Path(root)
    rows = read_jsonl(root/'corpus.jsonl')
    docs = {r['doc_id']: r['title']+'\n'+r['abstract'] for r in rows}
    queries = read_jsonl(root/'queries.jsonl')
    if len(docs) != len(rows) or len({q['query_id'] for q in queries}) != len(queries):
        raise ValueError('Duplicate IDs')
    return docs, queries


def load_qrels(path):
    result = {}
    with open(path, encoding='utf-8', newline='') as f:
        for row in csv.DictReader(f, delimiter='\t'):
            q, d, g = row['query_id'], row['doc_id'], int(row['relevance'])
            if g not in (0,1,2) or d in result.setdefault(q, {}):
                raise ValueError('Invalid or duplicate judgment')
            result[q][d] = g
    return result



def validate(docs,queries,qrels,min_docs=5000,min_queries=20,min_judgments=10):
    if len(docs)<min_docs or len(queries)<min_queries: raise ValueError('Corpus or query set below minimum')
    qids={q['query_id'] for q in queries}
    if set(qrels)!=qids: raise ValueError('Query/judgment IDs differ')
    for q in queries:
        if q['split'] not in ('dev','test') or not q['text'].strip(): raise ValueError('Invalid query')
        grades=qrels[q['query_id']]
        if len(grades)<min_judgments or not set(grades)<=docs.keys(): raise ValueError('Missing judgments or unknown documents')
    if {q['split'] for q in queries}!={'dev','test'}: raise ValueError('Need dev and test queries')


def write_jsonl(path,rows):
    path=Path(path); path.parent.mkdir(parents=True,exist_ok=True)
    temporary=path.with_suffix(path.suffix+'.tmp')
    with temporary.open('w',encoding='utf-8') as f:
        for row in rows: f.write(json.dumps(row,ensure_ascii=False)+'\n')
    temporary.replace(path)
