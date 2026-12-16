"""Re-run in a separate directory, preserving the submitted measurements."""
import argparse, os, shutil, subprocess, sys
from prepare import prepare, ROOT
import yaml

if __name__=='__main__':
    os.chdir(ROOT)
    p=argparse.ArgumentParser()
    p.add_argument('--fresh',action='store_true',help='Repeat pooling and Qwen grading, requires CUDA')
    a=p.parse_args()
    prepare(scale=True)
    folder=ROOT/'rerun'/('fresh' if a.fresh else 'frozen')
    data=folder/'data'
    data.mkdir(parents=True,exist_ok=True)
    cfg=yaml.safe_load((ROOT/'results/effective.yaml').read_text(encoding='utf8'))
    cfg.update(data=str(data),output=str(folder/'results'))
    config=folder/'config.yaml'
    config.write_text(yaml.safe_dump(cfg,sort_keys=False),encoding='utf8')
    names=['corpus.jsonl','scale_corpus.jsonl','corpus.manifest.json','queries.jsonl','query_candidates.jsonl','model_revisions.yaml']
    if not a.fresh:
        names+=['qrels.tsv','qrels_initial.tsv','tuning.json','selection.json']
    for name in names:
        shutil.copyfile(ROOT/'data'/name,data/name)
    cmd=['run.py','--device','cuda'] if a.fresh else ['reproduce.py']
    subprocess.run([sys.executable,*cmd,'--config',str(config)],check=True)
