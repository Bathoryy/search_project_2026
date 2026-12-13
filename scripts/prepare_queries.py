"""Check query identifiers and intent descriptions before creating a new pool."""
from collections import Counter

from src.data import load_queries


def prepare_queries():
    queries = load_queries()
    for row in queries:
        for key in ("query_id", "query", "intent"):
            if not isinstance(row.get(key), str) or not row[key].strip():
                raise ValueError(f"Пустое поле {key} у запроса {row.get('query_id')}")
        if any(c.isspace() for c in row["query_id"]):
            raise ValueError(f"Пробелы в query_id: {row['query_id']!r}")
    return queries


if __name__ == "__main__":
    rows = prepare_queries()
    print("Запросов", len(rows))
    print(dict(Counter(row.get("kind", "other") for row in rows)))
