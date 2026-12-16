import os, argparse, json
from prepare import prepare, ROOT
from src.service import TEST, EXTRA, DEFAULT, Service, load_articles

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--system',choices=TEST+EXTRA,default=DEFAULT)
    parser.add_argument('--query')
    parser.add_argument('--device',choices=['cpu','cuda','auto'],default='auto')
    parser.add_argument('--k',type=int,default=10,choices=range(1,101),metavar='1..100')
    args=parser.parse_args()
    os.chdir(ROOT)
    docs,meta=load_articles(prepare())
    result=json.loads((ROOT/'results/results.json').read_text(encoding='utf8'))
    model=Service(docs,result['metadata']['config'],result['selection'],args.device)[args.system]
    while True:
        try:
            q=(args.query if args.query is not None else input('query> ')).strip()
        except (EOFError,KeyboardInterrupt):
            break
        if not q: break
        for i,(d,s) in enumerate(model.search(q,args.k),1):
            print(f'{i}. {docs[d].splitlines()[0]} ({meta[d][0]}) {s:.4f} https://arxiv.org/abs/{d}')
        if args.query is not None: break

if __name__=='__main__': main()
