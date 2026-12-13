import json
from hashlib import file_digest
from pathlib import Path

CORPUS = Path("data/corpus.jsonl")
QUERIES = Path("data/queries.jsonl")


def sha256(path):
    with open(path, "rb") as f:
        return file_digest(f, "sha256").hexdigest()


def read_jsonl(path):
    with open(path, encoding="utf-8") as file:
        return [json.loads(line) for line in file if line.strip()]


def load_corpus():
    manifest = json.loads(Path("data/manifest.json").read_text())
    if sha256(CORPUS) != manifest["sha256"]:
        raise ValueError("Содержимое corpus.jsonl отличается от manifest.json")
    return read_jsonl(CORPUS)


def load_queries():
    queries = read_jsonl(QUERIES)
    if not queries or len({q["query_id"] for q in queries}) != len(queries):
        raise ValueError("Нужны запросы с уникальными query_id")
    return queries
