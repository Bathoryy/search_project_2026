"""Small local BM25 demo and a blind labeling form. The server is read-only."""
import argparse
import json
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from shutil import copyfileobj
from urllib.parse import parse_qs, urlsplit

from src.pipeline import DEFAULT_CONFIG, build_retriever, load_config
from src.data import load_corpus, load_queries, read_jsonl
from src.inverted_index import tokenize


class Handler(BaseHTTPRequestHandler):
    def send_data(self, data, kind="application/json; charset=utf-8", code=200):
        if not isinstance(data, bytes):
            data = json.dumps(data, ensure_ascii=False).encode()
        self.send_response(code)
        self.send_header("Content-Type", kind)
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(data)

    def serve_file(self, path, mime, download=False):
        if not path or not path.is_file():
            self.send_error(404)
            return
        self.send_response(200)
        self.send_header("Content-Type", mime)
        self.send_header("Content-Length", str(path.stat().st_size))
        if download:
            self.send_header("Content-Disposition", f'attachment; filename="{path.name}"')
        self.end_headers()
        with path.open("rb") as f:
            copyfileobj(f, self.wfile)

    def do_GET(self):
        url = urlsplit(self.path)
        if url.path == "/":
            return self.serve_file(Path("src/index.html"), "text/html; charset=utf-8")
        if url.path == "/eda.png":
            return self.serve_file(Path("results/eda.png"), "image/png")
        if url.path == "/eda.ipynb":
            return self.serve_file(Path("notebooks/eda.ipynb"), "application/octet-stream", True)
        if url.path == "/research-search.zip":
            return self.serve_file(bundle, "application/zip", True)
        if url.path == "/api/state":
            return self.send_data({"queries": queries, "bundle": bool(bundle),
                                   "docs": model.index.n, "terms": len(model.index.postings),
                                   "k1": model.k1, "b": model.b})
        if url.path == "/api/pool":
            return self.send_data(judging)
        if url.path == "/api/search":
            query = parse_qs(url.query).get("q", [""])[0].strip()
            if len(query) > 400 or len(tokenize(query)) > 48:
                return self.send_data({"error": "Сократите запрос до 48 слов и 400 символов."}, code=400)
            results = []
            for doc_id, score in model.search(query, k=10):
                doc = docs[doc_id]
                terms = [t for t in dict.fromkeys(tokenize(query))
                         if doc_id in model.index.postings.get(t, {})]
                results.append({**doc, "score": round(score, 3), "matched": terms})
            return self.send_data(results)
        self.send_error(404)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=3000)
    parser.add_argument("--bundle", type=Path, help="Optional downloadable project archive")
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    args = parser.parse_args()
    config = load_config(args.config)
    bundle = args.bundle
    if bundle and not bundle.is_file():
        parser.error("Archive not found")
    queries = load_queries()
    judging = read_jsonl("results/pool.jsonl")
    docs = {d["doc_id"]: d for d in load_corpus()}
    model = build_retriever(docs.values(), config)
    server = ThreadingHTTPServer((args.host, args.port), Handler)
    print(f"http://{args.host}:{args.port}/", flush=True)
    server.serve_forever()
