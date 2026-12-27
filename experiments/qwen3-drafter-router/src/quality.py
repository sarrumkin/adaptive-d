"""Task diagnostics, separate from speed and token parity. Generated code is never executed."""
import argparse
import ast
from functools import cache
import gzip
import json
import os
from pathlib import Path
import re
import subprocess
import unicodedata

from evidence import DATA, ROOT, read, rows_for
from fetch import sha

NUMBER = re.compile(r"[-+]?(?:\d{1,3}(?:[,.\u00a0\u202f ]\d{3})+(?!\d)|\d+)(?:[.,]\d+)?")
FN = re.compile(r"^(?:function|def)\s+([A-Za-z_]\w*)\s*\(", flags=re.MULTILINE)


@cache
def translation_metric():
    from sacrebleu.metrics import CHRF
    return CHRF(char_order=6, word_order=0, beta=2, lowercase=False, whitespace=False)


def normalize(text):
    return " ".join(unicodedata.normalize("NFKC", text).casefold().split()).strip(" \"'«»“”.,?!:;。")


def last_number(text):
    matches = NUMBER.findall(unicodedata.normalize("NFKC", text).replace("−", "-"))
    if not matches:
        return None
    token = matches[-1]
    if re.fullmatch(r"[-+]?[1-9]\d{0,2}(?:[,.\s]\d{3})+", token):
        token = re.sub(r"[,.\s]", "", token)
    token = token.replace(" ", "").replace(",", ".")
    try:
        n = float(token)
        return int(n) if n.is_integer() else None
    except (ValueError, OverflowError):
        return None


def code_syntax(text, name, python):
    code = text.strip()
    fence = re.fullmatch(r"```[^\n]*\n(.*?)\n?```", code, re.S)
    if fence:
        code = fence[1].strip()
    if python:
        try:
            tree = ast.parse(code)
            return any(isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef)) and n.name == name
                       for n in tree.body)
        except (SyntaxError, ValueError, RecursionError):
            return False
    if not re.search(r"^\s*(?:async\s+)?function\s+" + re.escape(name) + r"\s*\(", code, re.M):
        return False
    # Node checks standard input as source text without running it or importing it.
    check = subprocess.run(["node", "--check", "--input-type=commonjs"], text=True, input=code,
                           env={"PATH": os.environ["PATH"]}, capture_output=True, timeout=5)
    return check.returncode == 0


def score(row, prompt, reference, text):
    task = row["family"]
    if task == "translation":
        return dict(chrf2=translation_metric().sentence_score(text, [reference]).score)
    if task == "qa":
        return dict(exact=any(normalize(text) == normalize(ref) for ref in reference))
    if task == "math":
        given, gold = last_number(text), last_number(reference)
        assert gold is not None
        return dict(given=given, gold=gold, correct=row["stop"] == "eos" and given == gold)
    name = FN.search(prompt)[1]
    return dict(name=name, syntax=code_syntax(text, name, row["id"].startswith("humaneval-py/")))


def summarize(rows, split="test"):
    results = {}
    blocks = {"test": 12, "replication": 30}[split]
    for family, metric in (("translation", "chrf2"), ("math", "correct"),
                           ("qa", "exact"), ("code", "syntax")):
        subset = [r for r in rows if r["family"] == family]
        assert len(subset) == blocks * (3 if family in ("translation", "math") else 2)
        total = sum(r["scores"][metric] for r in subset)
        results[family] = dict(n=len(subset), limit=sum(r["stop"] == "limit" for r in subset),
                               metric=metric, value=total / len(subset) if family == "translation" else total)
    return results


def check_stored(split="test"):
    """Rebuild the published table from per-response scores, without downloading references."""
    directory = ROOT / "analysis" / ("replication" if split == "replication" else "")
    records = json.loads(gzip.decompress((directory / "scores.json.gz").read_bytes()))
    decoded = json.loads(gzip.decompress((directory / "decoded.json.gz").read_bytes()))
    counts = {m: 0 for m in read(DATA / split / "stage.json")["modes"]}
    assert set(counts) == set(records) == set(decoded)
    seen = {}
    for r in rows_for(split):
        mode = r["mode"]
        i = counts[mode]
        item, text = records[mode][i], decoded[mode][i]
        assert all(item[k] == r[k] for k in ("rep", "block", "position", "id", "family", "stop"))
        key = (item["id"], item["stop"], tuple(r["tokens"]))
        assert seen.setdefault(key, (text, item["scores"])) == (text, item["scores"])
        if r["family"] == "math":
            result = item["scores"]
            assert last_number(text) == result["given"]
            assert result["correct"] == (item["stop"] == "eos" and result["given"] == result["gold"])
        counts[mode] += 1
    expected = {"test": 240, "replication": 600}[split]
    assert all(n == len(records[m]) == len(decoded[m]) == expected for m, n in counts.items())
    return {m: summarize([r for r in items if r["rep"] == 0], split) for m, items in records.items()}


def main(work, dest, split="test"):
    from tokenizers import Tokenizer
    tokfile = work / "models/tokenizer/tokenizer.json"
    assert sha(tokfile) == read(ROOT / "models.json")["tokenizer/tokenizer.json"]["sha256"]
    tok = Tokenizer.from_file(str(tokfile))
    inputs = work / "inputs" / (split + ".json")
    assert sha(inputs) == read(DATA / split / "stage.json")["input_sha256"]
    refs = work / "inputs" / (split + "-refs.json")
    ref_sha = {"test": "4c3e53a84b3c5be07f8123f7360ccd50c20ab14864bf623c64d090566046f525",
               "replication": "49e089340b1d4ed5f0a1f44da7116af40877e271a1a30447232dbc22c1db88a1"}
    assert sha(refs) == ref_sha[split]
    prompts, refs = {r["id"]: r["prompt"] for r in read(inputs)}, read(refs)
    output, decoded, cache = {}, {}, {}
    for r in rows_for(split):
        ident = r["id"]
        key = (ident, r["stop"], tuple(r["tokens"]))
        if key not in cache:
            text = tok.decode(r["tokens"], skip_special_tokens=True)
            cache[key] = (text, score(r, prompts[ident], refs[ident], text))
        text, metrics = cache[key]
        item = {field: r[field] for field in ("rep", "block", "position", "id", "family", "stop")}
        item["scores"] = metrics
        decoded.setdefault(r["mode"], []).append(text)
        output.setdefault(r["mode"], []).append(item)
    overview = {mode: summarize([r for r in part if r["rep"] == 0], split) for mode, part in output.items()}
    node_version = subprocess.check_output(["node", "--version"], text=True).strip()
    results = dict(first_pass=overview, node=node_version, measurements=output)
    dest.mkdir(exist_ok=True, parents=True)
    (dest / "quality.json").write_text(json.dumps({k: v for k, v in results.items() if k != "measurements"},
                                                  indent=2, ensure_ascii=False) + "\n")
    for filename, obj in (("scores", output), ("decoded", decoded)):
        data = json.dumps(obj, ensure_ascii=False, separators=(",", ":")).encode()
        (dest / (filename + ".json.gz")).write_bytes(gzip.compress(data, mtime=0))
    print("first pass", json.dumps({"ar": overview["ar"], "adaptive": overview["adaptive"]}))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("work", type=Path)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--split", choices=("test", "replication"), default="test")
    args = parser.parse_args()
    out = args.out or ROOT / "analysis" / ("replication" if args.split == "replication" else "")
    main(args.work, out, args.split)
