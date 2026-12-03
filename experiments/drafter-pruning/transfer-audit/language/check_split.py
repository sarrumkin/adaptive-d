"""Audit the measured Gazeta inputs against the source splits and fitted vocabulary."""

import hashlib
import json
import re
import struct
import sys
import unicodedata
from collections import Counter, defaultdict
from datetime import date
from pathlib import Path
from urllib.parse import urlsplit

from tokenizers import Tokenizer

STUDY = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(STUDY / "model"))
from shortlist import GGUF, digest, load_ids


def read(path):
    return json.loads(path.read_bytes())


def words(text):
    return re.findall(r"[^\W_]+", unicodedata.normalize("NFKC", text).casefold())


def fingerprints(row):
    url = urlsplit(row["url"])
    text = row["text"]
    return {
        "url": url.netloc.lower().removeprefix("www.") + url.path.rstrip("/"),
        "excerpt": " ".join(words(text[:2000])),
        "article": " ".join(words(text)),
        "summary": " ".join(words(row["summary"])),
    }


def fivegrams(tokens):
    return set(zip(tokens, tokens[1:], tokens[2:], tokens[3:], tokens[4:]))


def verify_split():
    assets = read(STUDY / "model/assets.json")
    corpus = STUDY / "local-assets/Gazeta"
    data = STUDY / "data"
    inputs = read(data / "inputs.json")
    excludes = read(data / "exclude.json")
    urls, prefixes = set(excludes["urls"]), set(excludes["prefix_sha256"])
    tokenizer = Tokenizer.from_file(str(STUDY / "local-assets/tokenizer.json"))
    teachers = {
        r["line"]: r
        for r in map(json.loads, (data / "teacher.jsonl").read_text().splitlines())
    }
    reference = inputs["test"][0]["text"]
    header, body = reference.split("\n\n", 1)
    footer = body[2000:]
    target_keys = defaultdict(lambda: defaultdict(set))
    heldout = {}
    inverted = defaultdict(list)
    evidence = {}
    date_ranges = {}
    dates_seen = defaultdict(list)
    panel_dates = defaultdict(list)
    source_hashes = {}
    collisions = defaultdict(lambda: defaultdict(set))
    nearest = defaultdict(dict)
    counts = Counter()

    for split, suffix, stages in [
        ("test", "test", ("test",)),
        ("validation", "val", ("calibration", "selection")),
        ("train", "train", ()),
    ]:
        selected = {r["line"]: (stage, r) for stage in stages for r in inputs[stage]}
        if stages:
            assert len(selected) == sum(len(inputs[stage]) for stage in stages)
        sha = hashlib.sha256()
        with (corpus / f"gazeta_{suffix}.jsonl").open("rb") as stream:
            for number, raw in enumerate(stream, 1):
                sha.update(raw)
                counts[split] += 1
                row = json.loads(raw)
                day = date.fromisoformat(row["date"][:10]).isoformat()
                dates_seen[split].append(day)
                if split == "test" and number not in selected:
                    continue
                excerpt = row["text"][:2000]
                excerpt_hash = hashlib.sha256(excerpt.encode()).hexdigest()
                if number in selected:
                    stage, record = selected[number]
                    prompt = header + "\n\n" + excerpt + footer
                    assert (
                        record["url"],
                        record["row_sha256"],
                        record["excerpt_sha256"],
                    ) == (row["url"], hashlib.sha256(raw).hexdigest(), excerpt_hash)
                    assert (
                        record["text"] == prompt
                        and tokenizer.encode(prompt, add_special_tokens=False).ids
                        == record["ids"]
                    )
                    counts[stage + "_rows_verified"] += 1
                    panel_dates[stage].append(day)
                if split == "test":
                    for field, value in fingerprints(row).items():
                        assert value and value not in target_keys[field], (
                            field,
                            number,
                        )
                        target_keys[field][value].add(number)
                    shingles = fivegrams(words(excerpt))
                    heldout[number] = len(shingles)
                    for key in shingles:
                        inverted[key].append(number)
                    evidence[number] = {
                        "test_line": number,
                        "url": row["url"],
                        "date": day,
                    }
                    continue

                relevant_groups = [split]
                if number in selected:
                    relevant_groups.append(selected[number][0])
                if split == "train":
                    if row["url"] not in urls and excerpt_hash not in prefixes:
                        counts["editorial_fit"] += 1
                        relevant_groups.append("editorial_fit")
                    if number in teachers:
                        prompt = header + "\n\n" + excerpt + footer
                        assert (
                            tokenizer.encode(prompt, add_special_tokens=False).ids
                            == teachers[number]["prompt"]
                        )
                        counts["teacher_fit"] += 1
                        relevant_groups.append("teacher_fit")
                        if "editorial_fit" in relevant_groups:
                            counts["teacher_also_in_editorial"] += 1
                for field, value in fingerprints(row).items():
                    for group in relevant_groups:
                        collisions[group][field].update(
                            target_keys[field].get(value, ())
                        )
                overlap = Counter()
                for key in fivegrams(words(row["text"])):
                    for test_line in inverted.get(key, ()):
                        overlap[test_line] += 1
                for test_line in heldout if number == 1 else overlap:
                    shared = overlap[test_line]
                    best = nearest[test_line].get(split)
                    if best is None or shared > best["shared_5grams"]:
                        nearest[test_line][split] = {
                            "line": number,
                            "url": row["url"],
                            "date": day,
                            "shared_5grams": shared,
                            "of": heldout[test_line],
                            "fraction": shared / heldout[test_line],
                        }
        source_hashes[split] = sha.hexdigest()
        assert (
            sha.hexdigest()
            == assets["dataset"]["files_sha256"][f"gazeta_{suffix}.jsonl"]
        )
        date_ranges[split] = [min(dates_seen[split]), max(dates_seen[split])]

    assert len(heldout) == 30 and counts["teacher_fit"] == len(teachers) == 96
    assert (
        counts["editorial_fit"]
        == read(data / "fit-vocabulary/summary.json")["editorial_articles"]
    )
    assert counts["calibration_rows_verified"] == counts["selection_rows_verified"] == 8
    for stage, dates in panel_dates.items():
        date_ranges[stage + "_panel"] = [min(dates), max(dates)]

    rows = [
        r
        for r in map(json.loads, (data / "test/test.jsonl").read_text().splitlines())
        if r["mode"] in ("ar", "stock-k2", "freq-8192-k2")
    ]
    measured = {(r["line"], r["pass"], r["mode"]) for r in rows}
    assert len(rows) == len(measured) and measured == {
        (line, repeat, mode)
        for line in heldout
        for repeat in (0, 1)
        for mode in ("ar", "stock-k2", "freq-8192-k2")
    }
    for r in rows:
        rec = inputs["test"][r["index"]]
        assert rec["line"] == r["line"] and len(rec["ids"]) == r["prompt_length"]

    exported = read(data / "export-vocabulary/freq-8192-ids.json")
    mandatory = list(dict.fromkeys(exported["mandatory"].values()))
    rank = load_ids(data / "fit-vocabulary/freq-8192.json")
    assert (mandatory + [i for i in rank if i not in mandatory])[:8192] == exported[
        "ids"
    ]
    path = STUDY / "weights" / assets["selected"]["filename"]
    weight_sha = digest(path)
    assert weight_sha == read(data / "test/frozen-promotion.json")["sha256"]
    gguf = GGUF(path)
    with path.open("rb") as f:
        f.seek(gguf.data_start + gguf.by_name["d2t"]["offset"])
        assert list(struct.unpack("<8192i", f.read(8192 * 4))) == exported["ids"]
    return {
        "source_sha256": source_hashes,
        "weight_sha256": weight_sha,
        "counts": dict(counts),
        "measured_requests_per_mode": len(heldout) * 2,
        "date_ranges": date_ranges,
        "matching_test_lines_by_source": {
            group: {field: sorted(lines) for field, lines in fields.items()}
            for group, fields in collisions.items()
        },
        "nearest_by_excerpt_5gram_containment": [
            dict(**evidence[line], nearest=nearest[line]) for line in sorted(heldout)
        ],
    }


if __name__ == "__main__":
    print(json.dumps(verify_split(), ensure_ascii=False, indent=2))
