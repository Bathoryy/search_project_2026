import argparse
from pathlib import Path
from src.data import read_jsonl,write_jsonl

if __name__=='__main__':
    p=argparse.ArgumentParser(); p.add_argument('--source',default='data/query_candidates.jsonl'); p.add_argument('--output',default='data/queries.jsonl'); p.add_argument('--confirm-reviewed',action='store_true'); a=p.parse_args()
    if not a.confirm_reviewed: p.error('Review and adapt candidate queries with your team first; then confirm')
    if Path(a.output).exists(): p.error('Refusing to overwrite existing queries')
    write_jsonl(a.output,read_jsonl(a.source))
