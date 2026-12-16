"""Rebuild the two byte-identical input files without a second copy in Git."""
import argparse, gzip, hashlib, json, os, struct, mmap
from pathlib import Path
from array import array

ROOT = Path(__file__).resolve().parent

def sha(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()

def prepare(scale=False):
    data = ROOT / 'data'
    profile = json.loads((data/'profile500.json').read_text())
    path = data/'corpus.jsonl'
    def install(target, expected, blocks):
        if target.exists():
            if sha(target) != expected:
                raise ValueError(f'Проверьте изменённый файл {target}. Автозамена отключена.')
            return
        print('Сборка', target.name, flush=True)
        tmp = target.with_suffix(f'.{os.getpid()}.tmp')
        try:
            with tmp.open('wb') as out:
                for block in blocks:
                    out.write(block)
            if sha(tmp) != expected:
                raise ValueError(f'Не совпадает SHA-256 {target.name}')
            tmp.replace(target)
        finally:
            tmp.unlink(missing_ok=True)
    def chunks():
        for i in range(5):
            with gzip.open(ROOT/f'corpus/arxiv-{i}.jsonl.gz','rb') as part:
                while block := part.read(1024**2):
                    yield block
    def reordered():
        offsets = array('Q',[0])
        with path.open('rb') as f:
            for line in f:
                offsets.append(offsets[-1]+len(line))
            with mmap.mmap(f.fileno(),0,access=mmap.ACCESS_READ) as m:
                for i, in struct.iter_unpack('<I',(ROOT/'corpus/scale.idx').read_bytes()):
                    yield m[offsets[i]:offsets[i+1]]
    install(path,profile['corpus_sha256'],chunks())
    if scale:
        install(data/'scale_corpus.jsonl',profile['scale_sha256'],reordered())
    return path

if __name__ == '__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--scale',action='store_true')
    print(prepare(p.parse_args().scale))
