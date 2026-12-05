"""Reconstruct the selected 70/30 Gazeta ranking from the two train sources."""
import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
from tokenizers import Tokenizer

ROOT = Path(__file__).resolve().parents[1]


sys.path.insert(0, str(ROOT / "model"))
from task_vocabulary import rank_tokens


def check(path, expected):
    with path.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != expected:
            raise ValueError(f"Unexpected SHA-256: {path}")


def fit(corpus, tokenizer_path):
    assets = json.loads((ROOT / "model/assets.json").read_text())
    fit_dir = ROOT / "data/fit-vocabulary"
    original = json.loads((fit_dir / "summary.json").read_text())
    teacher = ROOT / "data/teacher.jsonl"
    check(corpus, original["corpus_sha256"])
    check(teacher, original["teacher_sha256"])
    check(tokenizer_path, assets["tokenizer"]["sha256"])
    tokenizer = Tokenizer.from_file(str(tokenizer_path))
    excludes = json.loads((ROOT / "data/exclude.json").read_text())
    urls, excerpts = set(excludes["urls"]), set(excludes["prefix_sha256"])
    editorial = np.zeros(128000, dtype=np.int64)
    generated = np.zeros_like(editorial)
    for line in teacher.read_text().splitlines():
        row = json.loads(line)
        np.add.at(generated, row["tokens"][:row["content_tokens"]], 1)

    def consume(texts):
        for encoded in tokenizer.encode_batch(texts, add_special_tokens=False):
            np.add.at(editorial, encoded.ids, 1)

    count = 0
    batch = []
    with corpus.open("rb") as stream:
        for raw in stream:
            row = json.loads(raw)
            if row["url"] in urls or hashlib.sha256(row["text"][:2000].encode()).hexdigest() in excerpts:
                continue
            count += 1
            batch.append(row["summary"])
            if len(batch) == 128:
                consume(batch)
                batch.clear()
    if batch:
        consume(batch)
    if (count, editorial.sum(), generated.sum()) != (original["editorial_articles"],
            original["editorial_tokens"], original["teacher_tokens"]):
        raise ValueError("Train counts differ from the measured fit")
    rank = rank_tokens(editorial, generated)
    if rank != json.loads((fit_dir / "freq-8192.json").read_text()):
        raise ValueError("Ranking differs from the frozen ORX fit")
    return rank


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("train_jsonl", type=Path)
    parser.add_argument("tokenizer_json", type=Path)
    args = parser.parse_args()
    print(json.dumps(fit(args.train_jsonl, args.tokenizer_json), separators=(",", ":")))
