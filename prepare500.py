"""Prepare and check the corpus only. Run from the project directory."""
from pathlib import Path
import sys, hashlib, json, collections, tempfile
import yaml
from scripts.prepare_data import prepare

SIZE=500000
ORIGINAL='b5086d3697578b80599fd6309f3e6f863aa71be44a3748a6c16a6f16f01aed8f'
QHASH='ef5c0de1d7e4771bb9328fcfc227f6c7a8985d36a6156c3bbfd1d040653d92d5'
def sha(path):
    with open(path,'rb') as f:
        return hashlib.file_digest(f,'sha256').hexdigest() if hasattr(hashlib,'file_digest') else slow_hash(f)
def slow_hash(f):
    h=hashlib.sha256()
    for b in iter(lambda:f.read(2**20),b''): h.update(b)
    return h.hexdigest()
def check(ok,why):
    if not ok: raise ValueError(why)
def main(snapshot):
    cfg=yaml.safe_load(Path('configs/default.yaml').read_text())
    check(cfg['corpus_size']==cfg['scale_size']==SIZE and cfg['seed']==20260605,'Unexpected configuration')
    data=Path('data')
    check(sha(data/'queries.jsonl')==QHASH,'Incorrect query set')
    files=['corpus.jsonl','scale_corpus.jsonl','corpus.manifest.json','profile500.json']
    if not (data/files[-1]).exists():
        check(not any((data/n).exists() for n in files+['run_manifest.json','selection.json','cache','qrels.tsv','qrels_initial.tsv']), 'Incomplete or unrelated data directory. Start in a fresh directory.')
        check(snapshot and Path(snapshot).is_file(),'Attach arxiv-metadata-oai-snapshot.json')
        print('Reading snapshot, selecting 500000 unique IDs ...',flush=True)
        with tempfile.TemporaryDirectory(dir=data) as tmp:
            d=Path(tmp)
            prepare(snapshot,d/files[0],SIZE,cfg['seed'],scale_size=SIZE)
            info=json.loads((d/files[2]).read_text())
            check(info['size']==info['scale_size']==SIZE,'Wrong corpus size')
            info['scale_sha256']=sha(d/files[1])
            years=collections.Counter(); cats=collections.Counter(); ids=set()
            with (d/files[0]).open(encoding='utf-8') as f:
                for line in f:
                    r=json.loads(line)
                    check(r['doc_id'] not in ids and r['title'] and r['abstract'],'Duplicate or empty record')
                    ids.add(r['doc_id']); years[r['year']]+=1; cats.update(r['categories'])
            check(len(ids)==SIZE,'Wrong unique count')
            with (d/files[1]).open(encoding='utf-8') as f:
                for line in f: ids.remove(json.loads(line)['doc_id'])
            check(not ids,'Mismatched scaling IDs')
            info.update(years=dict(sorted(years.items())),categories=dict(cats.most_common()),queries_sha256=QHASH)
            (d/files[-1]).write_text(json.dumps(info,indent=2))
            for n in files: (d/n).replace(data/n)
    else:
        info=json.loads((data/files[-1]).read_text())
        check(info['size']==info['scale_size']==SIZE and info['queries_sha256']==QHASH,'Wrong checkpoint')
        check(sha(data/files[0])==info['corpus_sha256'] and sha(data/files[1])==info['scale_sha256'],'Damaged corpus')
        if snapshot: check(sha(snapshot)==info['snapshot_sha256'],'Snapshot differs from saved run')
    print('Snapshot SHA-256:',info['snapshot_sha256'])
    if info['snapshot_sha256']!=ORIGINAL: print('NOTE: snapshot differs from the original 100k experiment.')
    print('By year:',info['years'])
    print('READY: 500000 unique articles, 150 queries',flush=True)
if __name__=='__main__': main(sys.argv[1] if len(sys.argv)>1 else None)
