import argparse
import csv
from pathlib import Path
from src.data import load_qrels


def export_judgments(source,destination):
    rows=[]; seen=set()
    with open(source,encoding='utf-8',newline='') as f:
        for row in csv.DictReader(f,delimiter='\t'):
            pair=(row['query_id'],row['doc_id']); grade=row['relevance'].strip()
            if grade not in {'0','1','2'} or pair in seen: raise ValueError(f'Invalid/incomplete judgment: {pair}')
            seen.add(pair); rows.append((*pair,int(grade)))
    destination = Path(destination)
    temporary = destination.with_suffix(destination.suffix+'.tmp')
    with temporary.open('w',encoding='utf-8',newline='') as f:
        w=csv.writer(f,delimiter='\t'); w.writerow(['query_id','doc_id','relevance']); w.writerows(sorted(rows))
    temporary.replace(destination)
    return load_qrels(destination)


if __name__=='__main__':
    p=argparse.ArgumentParser(); p.add_argument('source'); p.add_argument('destination'); p.add_argument('--confirm-human-reviewed',action='store_true'); a=p.parse_args()
    if not a.confirm_human_reviewed: p.error('Human review required')
    export_judgments(a.source,a.destination)
