"""Shared configuration and retriever factory for the application and experiments."""
from pathlib import Path

import yaml

from .bm25 import BM25

DEFAULT_CONFIG = Path(__file__).resolve().parents[1] / "configs" / "default.yaml"


def load_config(path=DEFAULT_CONFIG):
    config = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    if config["seed"] != 20260605:
        raise ValueError("Для этой версии корпуса нужен seed 20260605")
    depth, pool_depth = config["retrieval_depth"], config["pool_depth"]
    if not (isinstance(depth, int) and isinstance(pool_depth, int) and 10 <= pool_depth <= depth):
        raise ValueError("Ожидается 10 <= pool_depth <= retrieval_depth")
    return config


def build_retriever(documents, config, *, title_weight=1):
    return BM25(title_weight=title_weight, **config["bm25"]).fit(documents)
