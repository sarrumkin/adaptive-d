"""Measure output-vocabulary coverage on fixed translations and archived greedy summaries."""

import argparse
import hashlib
import json
import unicodedata
from collections import Counter
from itertools import batched
from pathlib import Path
from zipfile import ZipFile

import numpy as np
from tokenizers import Tokenizer

STUDY = Path(__file__).resolve().parents[2]
TATOEBA_SHA = "79938819b473fd4cf3f522b884601c36a19bbe6f28cd27b2c607cea708da18ec"
SAMPLE_SALT = "dspark-language-control-20261203/"
WIKI_RUN = "087e74f7-0d2a-4ee0-bb65-022e1d6dbc88"


def read(path):
    return json.loads(path.read_bytes())


def normalize(text):
    return " ".join(unicodedata.normalize("NFKC", text).casefold().split())


def parallel_sample(path):
    seen_en, seen_ru = set(), set()
    ranked = []
    with path.open("rb") as f:
        assert hashlib.file_digest(f, "sha256").hexdigest() == TATOEBA_SHA
    with (
        ZipFile(path) as archive,
        archive.open("Tatoeba.en-ru.en") as en,
        archive.open("Tatoeba.en-ru.ru") as ru,
    ):
        for line, (x, y) in enumerate(zip(en, ru, strict=True), 1):
            english, russian = x.decode().strip(), y.decode().strip()
            left, right = normalize(english), normalize(russian)
            if not left or not right or left in seen_en or right in seen_ru:
                continue
            seen_en.add(left)
            seen_ru.add(right)
            key = hashlib.sha256((SAMPLE_SALT + left + "\n" + right).encode()).digest()
            ranked.append((key, line, english, russian))
    ranked.sort()
    assert len(ranked) >= 110_000
    return ranked[:100_000] + ranked[110_000:], ranked[100_000:110_000], len(ranked)


def encoded(tokenizer, texts):
    for batch in batched(texts, 256):
        for result in tokenizer.encode_batch(list(batch), add_special_tokens=False):
            yield result.ids


def fit(rows, tokenizer, column, mandatory):
    counts = Counter()
    for seq in encoded(tokenizer, (r[column] for r in rows)):
        counts.update(seq)
    order = sorted(range(tokenizer.get_vocab_size()), key=lambda i: (-counts[i], i))
    chosen = (mandatory + [i for i in order if i not in mandatory])[:8192]
    assert len(set(chosen)) == 8192
    return chosen, {
        "tokens": counts.total(),
        "distinct_ids": len(counts),
        "zero_frequency_nonmandatory": sum(
            counts[i] == 0 and i not in mandatory for i in chosen
        ),
    }


def scores(sequences, vocabs):
    stats = {name: [] for name in vocabs}
    lengths = []
    for seq in sequences:
        lengths.append(len(seq))
        for name, ids in vocabs.items():
            stats[name].append(sum(t in ids for t in seq))
    return np.array(lengths), {k: np.array(v) for k, v in stats.items()}


def totals(panel):
    lengths, hits = panel
    return {
        "documents": len(lengths),
        "tokens": int(lengths.sum()),
        "covered": {name: int(vals.sum()) for name, vals in hits.items()},
    }


def paired_interval(russian, english):
    nr, hr = russian[0], russian[1]["gazeta"]
    ne, he = english[0], english[1]["gazeta"]
    assert len(nr) == len(ne)
    rng = np.random.default_rng(20261203)
    bootstrap = []
    for _ in range(100):
        sample = rng.integers(len(nr), size=(100, len(nr)))
        bootstrap.extend(
            hr[sample].sum(axis=1) / nr[sample].sum(axis=1)
            - he[sample].sum(axis=1) / ne[sample].sum(axis=1)
        )
    return {
        "difference_pp": float(100 * (hr.sum() / nr.sum() - he.sum() / ne.sum())),
        "ci95_pp": (100 * np.quantile(bootstrap, [0.025, 0.975])).tolist(),
    }


def content(rows, n):
    selected = [r for r in rows if r["mode"] == "ar" and r["pass"] == 0]
    assert len(selected) == len({r["line"] for r in selected}) == n
    return [r["tokens"][: r["content_tokens"]] for r in selected]


def run(archive, ru_ids=None):
    train, test, unique = parallel_sample(archive)
    tokenizer_path = STUDY / "local-assets/tokenizer.json"
    with tokenizer_path.open("rb") as f:
        assert (
            hashlib.file_digest(f, "sha256").hexdigest()
            == read(STUDY / "model/assets.json")["tokenizer"]["sha256"]
        )
    tokenizer = Tokenizer.from_file(str(tokenizer_path))
    vocab = read(STUDY / "data/export-vocabulary/freq-8192-ids.json")
    vocabs = {"gazeta": set(vocab["ids"])}
    rank = read(STUDY / "data/fit-vocabulary/freq-8192.json")
    assert rank[:2] == [124895, 124900]
    mandatory = list(dict.fromkeys([*vocab["mandatory"].values(), *rank[:2]]))
    n_train = {}
    panels = {}
    for language, column in [("en", 2), ("ru", 3)]:
        key = "tatoeba_" + language
        ranked, n_train[language] = fit(train, tokenizer, column, mandatory)
        vocabs[key] = set(ranked)
        if language == "ru" and ru_ids is not None:
            ru_ids.write_text(json.dumps(ranked) + "\n")
    for language, column in [("en", 2), ("ru", 3)]:
        panels["tatoeba_" + language] = scores(
            encoded(tokenizer, (r[column] for r in test)), vocabs
        )
    gazeta = map(json.loads, (STUDY / "data/test/test.jsonl").read_text().splitlines())
    panels["gazeta"] = scores(content(gazeta, 30), vocabs)
    wiki = STUDY / "wikilingua/data" / WIKI_RUN
    rows = (
        read(p)
        for panel in ["test", "extension"]
        for p in (wiki / panel / "rows").glob("0-*-ar.json")
    )
    panels["wikilingua"] = scores(content(rows, 60), vocabs)
    return {
        "tatoeba_archive_sha256": TATOEBA_SHA,
        "unique_pairs_in_archive": unique,
        "training_pairs": len(train),
        "training": n_train,
        "test_pairs": len(test),
        "test_line_order_sha256": hashlib.sha256(
            "\n".join(str(r[1]) for r in test).encode()
        ).hexdigest(),
        "vocab_sha256_sorted_ids": {
            k: hashlib.sha256(np.array(sorted(v), dtype="<i4").tobytes()).hexdigest()
            for k, v in vocabs.items()
        },
        "panels": {k: totals(v) for k, v in panels.items()},
        "gazeta_vocabulary_ru_minus_en": paired_interval(
            panels["tatoeba_ru"], panels["tatoeba_en"]
        ),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument(
        "--ru-ids", type=Path, help="Save the Russian control token IDs for export"
    )
    args = parser.parse_args()
    print(json.dumps(run(args.archive, args.ru_ids), indent=2))
