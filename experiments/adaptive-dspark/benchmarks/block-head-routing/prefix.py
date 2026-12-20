"""Descriptive K2 prefix signal. No synthetic switch timings."""
import gzip
import hashlib
import json
import struct
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
SHORT = HERE.parent / "multidomain"
HARD = HERE.parent / "intent-routing/headroom"
FAMILIES = {"FLORES-en-ru": "gazeta", "FLORES-ru-es": "spanish", "XQuAD-ru": "gazeta",
            "MGSM-es": "spanish", "HumanEval-py": "python"}
FORMAT = {"ru": "gazeta", "es": "spanish", "bcb": "python"}


def ids(name):
    if name == "spanish":
        vocab = set(struct.unpack("<8192i", (HERE / "spanish.i32").read_bytes()))
    else:
        source = HERE.parent / "free-generation/data/head-ids.json.gz"
        vocab = set(json.loads(gzip.decompress(source.read_bytes()))[name])
    assert len(vocab) == 8192 and min(vocab) >= 0 and max(vocab) < 128000
    return vocab


def panel(path, mode):
    grouped = defaultdict(dict)
    for line in path.read_text().splitlines():
        r = json.loads(line)
        if mode is None:
            if r["pass"] != "B":
                continue
            family = r["family"]
            head = FORMAT[family]
        else:
            family = r["cell"]
            if family not in FAMILIES:
                continue
            head = FAMILIES[family]
        if r["mode"] not in ("ar", "stock", mode or head):
            continue
        assert r["concurrent"] == r["submitted"] == 1
        assert len(r["tokens"]) == r["timings"]["predicted_n"]
        group = grouped[family, r["id"], head]
        assert r["mode"] not in group
        group[r["mode"]] = r

    for (family, key, head), group in grouped.items():
        s, a, ref = group["stock"], group[mode or head], group["ar"]
        assert a.get("head", head) == head
        assert all(s[k] == a[k] for k in ("native_stop", "tokens"))
        assert a["block"] == s["block"] == ref["block"]
        yield dict(family=family, id=key, head=head, n=len(s["tokens"]) - 1,
                   first_id=s["tokens"][0], starts_fence=s["text"].startswith("```"),
                   ar_diff=any(s[k] != ref[k] for k in ("native_stop", "tokens")),
                   missing=sum(t not in heads[head] for t in s["tokens"][:16]),
                   stock=s["timings"]["predicted_ms"], specialist=a["timings"]["predicted_ms"])


def group(rows):
    if not rows:
        return None
    n = sum(r["n"] for r in rows)
    times = {key: sum(r[key] for r in rows) / 1000 for key in ("stock", "specialist")}
    return dict(pairs=len(rows), slower=sum(r["specialist"] > r["stock"] for r in rows),
                faster=sum(r["specialist"] < r["stock"] for r in rows), tokens=n,
                seconds=times, tps={key: n / sec for key, sec in times.items()})


def summarize(rows):
    eligible = [r for r in rows if r["n"] >= 16]
    return dict(total=len(rows), ar_differences=sum(r["ar_diff"] for r in rows),
                too_short=len(rows) - len(eligible),
                covered=group([r for r in eligible if not r["missing"]]),
                missing=group([r for r in eligible if r["missing"]]))


def report(rows):
    return dict(all_pairs=summarize(rows), families={
        f: summarize([r for r in rows if r["family"] == f]) for f in sorted({r["family"] for r in rows})})


if __name__ == "__main__":
    heads = {name: ids(name) for name in set(FAMILIES.values())}
    hard_run, = json.loads((HARD / "runs.json").read_text())
    short = []
    results = {}
    for folder, mode, count in (("data", "guarded", 50), ("confirmation", "quoted", 30), ("open-set", "open", 30)):
        rows = list(panel(SHORT / folder / "rows.jsonl", mode))
        assert len(rows) == count
        results[mode] = summarize(rows)
        short.extend(rows)
    hard = list(panel(HARD / hard_run["rows"], None))
    assert len(hard) == 48
    py = [r for r in short + hard if r["head"] == "python"]
    assert 25797 not in heads["python"]
    assert all(r["starts_fence"] == (r["first_id"] == 25797) for r in py)
    fences = {f: sum(r["family"] == f and r["starts_fence"] for r in py) for f in ("HumanEval-py", "bcb")}
    sources = [HERE / "spanish.i32", HERE.parent / "free-generation/data/head-ids.json.gz"]
    digests = {f.name: hashlib.sha256(f.read_bytes()).hexdigest() for f in sources}
    print(json.dumps(dict(id_sha256=digests, short_panels=results, short=report(short),
                          hard=report(hard), python_first_id_25797=fences), indent=2))
