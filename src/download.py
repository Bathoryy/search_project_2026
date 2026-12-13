"""Скачивание только метаданных arXiv за 72 месяца, с проверкой SHA-256."""
from concurrent.futures import ThreadPoolExecutor
from hashlib import file_digest
from pathlib import Path
from shutil import copyfileobj
from time import sleep
from urllib.request import urlopen

REVISION = "2c4a95d5fbe68ec3b156674a412dbfcccb59abe9"
BASE = f"https://huggingface.co/datasets/open-index/open-arxiv/resolve/{REVISION}/data"
MONTHS = [f"{yr}-{mo:02}" for yr in range(2020, 2026) for mo in range(1, 13)]


def sha256(path):
    with open(path, "rb") as f:
        return file_digest(f, "sha256").hexdigest()


def fetch(month, folder, expected):
    target = folder / f"{month}.parquet"
    if target.exists() and sha256(target) == expected:
        return target
    tmp = target.with_suffix(".part")
    url = f"{BASE}/{month[:4]}/{target.name}"
    for attempt in range(4):
        try:
            with urlopen(url, timeout=90) as response, tmp.open("wb") as stream:
                copyfileobj(response, stream)
            if sha256(tmp) != expected:
                raise OSError(f"SHA-256 не совпадает для {month}")
            tmp.replace(target)
            return target
        except OSError:
            if attempt == 3:
                raise
            sleep(2 ** attempt)


def download(folder=Path("data/raw")):
    folder.mkdir(parents=True, exist_ok=True)
    hashes = dict(row.split() for row in Path("data/shards.sha256").read_text().splitlines())
    with ThreadPoolExecutor(max_workers=3) as executor:
        return list(executor.map(lambda m: fetch(m, folder, hashes[m]), MONTHS))
