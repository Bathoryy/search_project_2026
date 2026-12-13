"""Build the frozen 50k sample of Open arXiv. Run from the repository root."""
import heapq
import json
from collections import Counter
from hashlib import sha256
from pathlib import Path

from src.download import REVISION, download, sha256 as file_hash

SEED = 20260605
TOPICS = {"cs.LG", "cs.CL", "cs.IR", "cs.CV", "cs.AI", "stat.ML"}
COLUMNS = ["id", "categories", "title", "abstract", "authors_parsed"]


def normalize(text):
    return " ".join((text or "").split())


def sample_key(doc_id):
    return sha256(f"{SEED}:{doc_id}".encode()).digest()


def author_names(field):
    # arXiv stores [last, first, suffix, ...affiliations].
    parsed = json.loads(field or "[]")
    return [normalize(f"{first} {last} {suffix}") for last, first, suffix, *_ in parsed]


def candidates(files, stats):
    import pyarrow.parquet as pq

    ids, texts = set(), set()
    for path in files:
        for batch in pq.ParquetFile(path).iter_batches(batch_size=2048, columns=COLUMNS):
            for row in batch.to_pylist():
                stats["raw"] += 1
                cats = (row["categories"] or "").split()
                if not TOPICS.intersection(cats):
                    stats["out_of_topic"] += 1
                    continue
                doc_id = normalize(row["id"])
                title, abstract = normalize(row["title"]), normalize(row["abstract"])
                if not (doc_id and title and abstract):
                    stats["missing_required"] += 1
                    continue
                if doc_id in ids:
                    stats["duplicate_id"] += 1
                    continue
                ids.add(doc_id)
                fingerprint = sha256(f"{title}\n{abstract}".casefold().encode()).digest()
                if fingerprint in texts:
                    stats["duplicate_text"] += 1
                    continue
                texts.add(fingerprint)
                stats["eligible"] += 1
                yield {
                    "doc_id": doc_id, "title": title, "abstract": abstract,
                    "authors": author_names(row["authors_parsed"]),
                    "categories": cats, "year": 2000 + int(doc_id[:2]),
                    "url": f"https://arxiv.org/abs/{doc_id}",
                }


def prepare():
    files = download()
    stats = Counter(dict.fromkeys(["raw", "out_of_topic", "missing_required",
                                   "duplicate_id", "duplicate_text", "eligible"], 0))
    docs = heapq.nsmallest(50_000, candidates(files, stats),
                           key=lambda d: (sample_key(d["doc_id"]), d["doc_id"]))
    if len(docs) != 50_000:
        raise ValueError(f"Недостаточно статей: {stats}")
    corpus = Path("data/corpus.jsonl")
    with corpus.open("w", encoding="utf-8", newline="\n") as out:
        for doc in sorted(docs, key=lambda d: d["doc_id"]):
            out.write(json.dumps(doc, ensure_ascii=False) + "\n")
    manifest = {
        "source": "https://huggingface.co/datasets/open-index/open-arxiv",
        "revision": REVISION, "seed": SEED, "any_category": sorted(TOPICS),
        "months": ["2020-01", "2025-12"], "counts": dict(stats),
        "sample": len(docs), "sha256": file_hash(corpus),
    }
    Path("data/manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    prepare()
