"""Verify the saved experiment and export compact files, without cached weights."""
from pathlib import Path
import json, zipfile
from prepare500 import check,sha,QHASH,SIZE

def main():
    data,out=Path('data'),Path('results')
    r=json.loads((out/'results.json').read_text())
    m=r['metadata']
    check(not m['fixture'] and m['document_count']==SIZE and m['query_count']==150,'Unexpected dataset')
    check(m['sha256']['queries.jsonl']==QHASH,'Queries changed')
    for f,h in m['sha256'].items(): check(sha(data/f)==h,f+' changed')
    check({s['documents'] for s in r['ann_extended'] if s['study']=='scaling'}=={10000,50000,100000,250000,500000},'Missing ANN sizes')
    for split,n in [('dev',50),('test',100)]:
        check({'bm25','dense','final','hybrid','splade','hybrid_colbert'}<=set(r[split]['table']),'Missing methods')
        for system in r[split]['table']:
            check(len(r[split]['runs'][system])==n,'Incomplete runs: '+system)
    files=['queries.jsonl','qrels_initial.tsv','qrels.tsv','annotation_manifest.json','selection.json','tuning.json','model_revisions.yaml','corpus.manifest.json','run_manifest.json','profile500.json']
    for p in [out/x for x in ['results.csv','report.pdf','report.md','effective.yaml','ann_extended.csv','judge_audit.json']]+[data/x for x in files]:
        check(p.is_file() and p.stat().st_size>0,str(p)+' missing')
    print('TEST  |  nDCG@10  |  p95, ms')
    for name,row in r['test']['table'].items():
        print(f"{name:20s} {row['ndcg@10']:.4f}  {row['p95_ms']:.1f}")
    for name,paths in [('results',sorted(out.rglob('*'))),('benchmark',[data/f for f in files])]:
        path=Path(f'research_search_{name}_500k.zip')
        with zipfile.ZipFile(path,'w',zipfile.ZIP_DEFLATED) as z:
            for p in paths:
                if p.is_file(): z.write(p,p.as_posix())
        print(path.resolve())
    print('DONE: 500000 documents, 50 Dev, 100 Test')
if __name__=='__main__': main()
