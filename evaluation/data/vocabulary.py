"""Reproduce the four Qwen3 frequency lists and the corresponding prefix features."""

import hashlib
import io
from itertools import islice
import json
from pathlib import PurePosixPath
import re
import tarfile
import tokenize

import numpy as np
import pyarrow.parquet as pq

from evaluation.data.panel import canonical, flores
from src.vocabulary.qwen import HEADS, MODEL_SIZE, SPECIAL, TOKEN_COUNT, digest, lexicon

# The previous Qwen experiment used the same tokenizer and generic frequency order.
ARCHIVED_FR32 = "34605ced3ad8465014f39a4de84ded4f12ba9fc1d7e81866c6b3a491cfc81e11"


def generic(cache, banned, reserved, stats):
    """Keep complete chats together and skip FLORES articles used by any panel."""
    data = pq.ParquetFile(cache / "ultrachat.parquet")
    chats = 0
    for batch in data.iter_batches(batch_size=64, columns=["messages"], use_threads=False):
        for row in batch.to_pylist():
            texts = [m["content"] for m in row["messages"]]
            if any(canonical(x) in banned for x in texts):
                continue
            yield from texts
            chats += 1
            if chats == 4096:
                break
        if chats == 4096:
            break
    if chats != 4096:
        raise ValueError("Incomplete UltraChat shard")
    urls, corpus = flores(cache, "dev")
    sentences = 0
    for idx, url in enumerate(urls):
        if url in reserved:
            continue
        for seq in corpus:
            if canonical(seq[idx]) not in banned:
                yield seq[idx]
                sentences += 1
    stats.update(chats=chats, sentences=sentences)


def russian(cache):
    with (cache / "gazeta_train.jsonl").open(encoding="utf-8") as f:
        for line in f:
            yield json.loads(line)["summary"]


def python(cache):
    """Read the same subset of Lib as in the LFM experiment, without extracting files."""
    with tarfile.open(cache / "Python-3.13.0.tar.xz", "r|xz") as archive:
        for entry in archive:
            path = PurePosixPath(entry.name)
            if not entry.isfile() or path.parts[:2] != ("Python-3.13.0", "Lib") or path.suffix != ".py":
                continue
            if len(path.parts) != 3 and path.parts[2] not in ("collections", "json", "re", "tomllib"):
                continue
            if set(path.parts) & {"test", "tests"}:
                continue
            raw = archive.extractfile(entry).read()
            encoding, _ = tokenize.detect_encoding(io.BytesIO(raw).readline)
            yield raw.decode(encoding)


def spanish(cache):
    with (cache / "es_gsd-ud-train.conllu").open(encoding="utf-8") as f:
        for line in f:
            if line.startswith("# text = "):
                yield line[9:].rstrip("\n")


def ranked(tokenizer, texts, banned, stats):
    """Count complete documents. Break ties by token ID, including zero-count tokens."""
    counts = np.zeros(TOKEN_COUNT, dtype=np.int64)
    documents = 0
    while batch := list(islice(texts, 32)):
        if any(canonical(text) in banned for text in batch):
            raise ValueError("Vocabulary document duplicates a panel prompt or body")
        for item in tokenizer.encode_batch(batch, add_special_tokens=False):
            np.add.at(counts, item.ids, 1)
        documents += len(batch)
    stats.update(documents=documents, tokens=int(counts.sum()), distinct=int(np.count_nonzero(counts)))
    counts[list(SPECIAL)] = counts.max() + 1
    return np.argsort(-counts, kind="stable").astype("<i4")


def indicators(text):
    """Twelve original LFM character classes in router feature order."""
    return (
        any(ch.isdigit() for ch in text), "\n" in text, text.isspace(),
        any(ch in "()[]{}=:+*-<>/|#" for ch in text), chr(96) in text,
        any(ch.isascii() and ch.isalpha() for ch in text),
        any("\u0400" <= ch <= "\u052f" for ch in text),
        any("\u3040" <= ch <= "\u30ff" or "\u4e00" <= ch <= "\u9fff" for ch in text),
        any("\u00c0" <= ch <= "\u02af" for ch in text), "_" in text, text.startswith(" "),
        "\ufffd" in text,
    )


def prefix_tables(tokenizer, order):
    # The GGUF has additional padding rows. They have no text and rank last.
    rank = np.log(np.arange(1, MODEL_SIZE + 1)).astype("<f8")
    rank[order] = rank[:TOKEN_COUNT].copy()
    flags = np.zeros((MODEL_SIZE, 12), dtype=bool)
    patterns = np.zeros(MODEL_SIZE, dtype="S6")
    for idx in range(TOKEN_COUNT):
        text = tokenizer.decode([idx], skip_special_tokens=False)
        flags[idx] = indicators(text)
        fence = re.sub("[^" + chr(96) + "]+", " ", text)
        if len(fence) >= 6:
            raise ValueError(f"Fence too long for token {idx}")
        patterns[idx] = fence
    return dict(rank=rank, indicators=flags, patterns=patterns)


def rebuild(cache, tokenizer, banned, urls, dest):
    """Produce a standalone vocabulary bundle from pinned source files."""
    special = sorted(t for t, obj in tokenizer.get_added_tokens_decoder().items() if obj.special)
    if tuple(special) != SPECIAL or set(tokenizer.get_vocab().values()) != set(range(TOKEN_COUNT)):
        raise ValueError("Expected the pinned Qwen3 tokenizer")
    dest.mkdir(parents=True, exist_ok=True)
    stats = {name: {} for name in HEADS}
    sources = {"fr32": generic(cache, banned, urls, stats["fr32"]), "russian": russian(cache),
               "python": python(cache), "spanish": spanish(cache)}
    hashes = {}
    for name, texts in sources.items():
        order = ranked(tokenizer, texts, banned, stats[name])
        path = dest / f"{name}.i32"
        order[:HEADS[name]].tofile(path)
        hashes[path.name] = digest(path)
        print(name, stats[name], hashes[path.name], flush=True)
        if name == "fr32":
            if hashes[path.name] != ARCHIVED_FR32:
                raise ValueError("FR32 differs from the original Qwen list")
            np.savez_compressed(dest / "lexicon.npz", **prefix_tables(tokenizer, order))
    hashes["lexicon.npz"] = digest(dest / "lexicon.npz")
    hashes["lexicon.bin"] = hashlib.sha256(lexicon(dest)).hexdigest()
    manifest = dict(tokenizer_sha256=digest(cache / "tokenizer.json"), model_size=MODEL_SIZE,
                    token_count=TOKEN_COUNT, special=SPECIAL, sizes=HEADS, counts=stats, sha256=hashes)
    (dest / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
