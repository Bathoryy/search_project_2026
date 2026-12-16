import argparse
import os
from pathlib import Path
os.environ.setdefault('OMP_NUM_THREADS', '4')
os.environ.setdefault('MKL_NUM_THREADS', '4')
from experiments.baseline import load_config
from scripts.auto import auto


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--config', default='configs/default.yaml')
    p.add_argument('--snapshot')
    p.add_argument('--device', choices=['auto','cuda','cpu'], default='auto')
    a = p.parse_args()
    os.environ.setdefault('OMP_NUM_THREADS', '4')
    os.environ.setdefault('MKL_NUM_THREADS', '4')
    import torch
    cfg = load_config(a.config)
    device = 'cuda' if a.device=='auto' and torch.cuda.is_available() else 'cpu' if a.device=='auto' else a.device
    import yaml
    from huggingface_hub import model_info
    root = Path(cfg['data'])
    root.mkdir(parents=True, exist_ok=True)
    lock = root/'model_revisions.yaml'
    saved = yaml.safe_load(lock.read_text()) if lock.exists() else {}
    revisions = {}
    for name in ('encoder','reranker','alternative_encoder','third_encoder','judge','secondary_judge','splade','colbert'):
        if name not in cfg: continue
        spec = cfg[name]
        spec['device'] = device
        model = spec['model_name']
        if not spec.get('revision') and not Path(model).is_dir():
            spec['revision'] = saved.get(model) or model_info(model).sha
        revisions[model] = spec.get('revision')
    lock.write_text(yaml.safe_dump(revisions))
    if device=='cuda' and not torch.cuda.is_available(): raise RuntimeError('CUDA requested but unavailable')
    effective = Path(cfg['output'])/'effective.yaml'
    effective.parent.mkdir(parents=True, exist_ok=True)
    effective.write_text(yaml.safe_dump(cfg | {'snapshot': None}, sort_keys=False))
    if device=='cpu':
        print('CPU mode: local LLM annotation can be very slow', flush=True)
    result = auto(cfg, a.snapshot)
    from report.generate import generate
    generate(result, Path(cfg['output'])/'report.md')
    from report.pdf import create
    create(result, Path(cfg['output'])/'report.pdf')
    print(result['test']['table'])


if __name__ == '__main__':
    main()
