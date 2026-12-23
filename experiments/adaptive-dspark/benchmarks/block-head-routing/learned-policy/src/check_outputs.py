"""Post-hoc content checks on saved stock K4 answers. No generation or scoring of the policy."""
import argparse
import csv
import gzip
import hashlib
import json
from pathlib import Path
import re
import unicodedata

from common import read, sha

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[4]
DATA = HERE / "data"
MANIFEST = HERE.parents[1] / "multidomain/sources.json"
DECLARATIONS = {"HumanEval-py": r"\bdef\s+(\w+)\s*\(",
                "MultiPL-E-js": r"\bfunction\s+(\w+)\s*\("}


def records(split):
    meta = read(DATA / "traces.json")[split]

    def rows(suffix, checksum):
        with gzip.open(DATA / "teacher" / (split + suffix + ".jsonl.gz")) as f:
            raw = f.read()
        assert hashlib.sha256(raw).hexdigest() == meta[checksum]
        return list(map(json.loads, raw.splitlines()))

    prompts = rows("-prompts", "prompts_sha256")
    replies = rows("", "responses_sha256")
    assert len(prompts) == len(replies) == meta["prompt_count"]
    pairs = list(zip(prompts, replies, strict=True))
    for q, r in pairs:
        assert all(q[k] == r[k] for k in ("panel", "block", "id", "cap"))
        assert len(r["rendered_ids"]) == r["prompt_length"] == r["timings"]["prompt_n"]
        assert r["timings"]["cache_n"] == 0
        assert r["tokens"].count(124902) == r["text"].count("</think>")
    return pairs


def verify_tokens(splits):
    from tokenizers import Tokenizer
    path = ROOT / "experiments/drafter-pruning/local-assets/tokenizer.json"
    assert sha(path) == "695be7802a0e4b8a81048f0ff5ebb7fc811a0ba5a6be63dbb24deb5a81096f41"
    tok = Tokenizer.from_file(str(path))
    for split, pairs in splits.items():
        tail = "</think>\n\n" if split == "direct_test" else ""
        for q, r in pairs:
            template = ("<|im_start|>user\n" + q["prompt"]
                        + "<|im_end|>\n<|im_start|>assistant\n<think>")
            assert tok.decode(r["rendered_ids"], skip_special_tokens=False) == template + tail
            text = tok.decode(r["tokens"], skip_special_tokens=False)
            assert text.removesuffix("<|im_end|>") == r["text"]


def source_answers(pairs):
    """Match the original questions, avoiding positional assumptions about the saved queue."""
    sources = read(MANIFEST)
    prompts = {q["id"]: q["prompt"] for q, _ in pairs if q["panel"] == "public"}

    def source(name):
        path = ROOT / sources[name]["local"]
        assert sha(path) == sources[name]["sha256"]
        return path

    answers = {}
    for lang in ("ru", "es", "ja"):
        with source(f"mgsm_{lang}.tsv").open(encoding="utf-8") as f:
            for i, (question, gold) in enumerate(csv.reader(f, delimiter="\t"), 1):
                key = f"MGSM-{lang}/{i}"
                if key in prompts:
                    assert prompts[key].endswith("\n\n" + question) and gold.isdecimal()
                    answers[key] = gold
    for lang in ("ru", "de"):
        for article in read(source(f"xquad.{lang}.json"))["data"]:
            for passage in article["paragraphs"]:
                for qa in passage["qas"]:
                    key = f"XQuAD-{lang}/{qa['id']}"
                    if key in prompts:
                        suffix = passage["context"] + "\n\n" + qa["question"]
                        assert prompts[key].endswith("\n\n" + suffix)
                        answers[key] = [a["text"] for a in qa["answers"]]
    assert set(answers) == {k for k in prompts if k.startswith(("MGSM-", "XQuAD-"))}
    return dict(sorted(answers.items()))


def words(text):
    return " " + " ".join(re.findall(r"\w+", unicodedata.normalize("NFKC", text).casefold())) + " "


def match(q, text, answers):
    key = q["id"]
    family = key.split("/")[0]
    if family.startswith("MGSM-"):
        return answers[key] in re.findall(r"\d+", unicodedata.normalize("NFKC", text))
    if family.startswith("XQuAD-"):
        return any(words(a) in words(text) for a in answers[key])
    if family in DECLARATIONS:
        pattern = DECLARATIONS[family]
        name, = re.findall(pattern, q["prompt"])
        return name in re.findall(pattern, text)
    assert family.startswith("FLORES-")
    return None


def audit(split, pairs, answers):
    by_task = {}
    for q, r in pairs:
        if q["panel"] != "public":
            continue
        category = q["id"].split("/")[0].rsplit("-", 1)[0]
        if category.startswith("FLORES-"):
            category = "FLORES"
        row = by_task.setdefault(category, dict(n=0, visible=0, capped=0, matches=[]))
        text = r["text"] if split == "direct_test" else r["text"].partition("</think>")[2]
        row["n"] += 1
        row["visible"] += bool(text.strip())
        row["capped"] += r["native_stop"] == "limit"
        hit = match(q, text, answers)
        if hit is None:
            row["matches"] = None
        elif hit:
            row["matches"].append(q["id"])
    return by_task


def check_matchers(prompts, answers):
    """Positive and empty controls for all 84 checked prompts, including truncated answers."""
    for q in prompts:
        if q["panel"] != "public" or q["id"].startswith("FLORES-"):
            continue
        # A code prompt contains the requested declaration. The other tasks have a gold key.
        candidate = answers.get(q["id"], q["prompt"])
        if isinstance(candidate, list):
            candidate = candidate[0]
        assert match(q, candidate, answers) and not match(q, "", answers), q["id"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sources", action="store_true",
                        help="Rebuild the key and verify token IDs from local source files")
    args = parser.parse_args()
    pairs = {k: records(k) for k in ("test", "direct_test")}
    original = [q for q, _ in pairs["test"] if q["panel"] != "chat"]
    assert original == [q for q, _ in pairs["direct_test"]]
    if args.sources:
        verify_tokens(pairs)
        answers = source_answers(pairs["test"])
    else:
        answers = read(HERE / "task-audit.json")["answers"]
    check_matchers(original, answers)
    results = {k: audit(k, rows, answers) for k, rows in pairs.items()}
    print(json.dumps(dict(sources_sha256=sha(MANIFEST), answers=answers, results=results),
                     ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
