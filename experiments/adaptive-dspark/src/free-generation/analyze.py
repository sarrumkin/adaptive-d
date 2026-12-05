"""Recompute native throughput, paired intervals, acceptance, and the vocabulary ceiling."""
from pathlib import Path
import gzip
import json
import re
import sys
import tarfile
import numpy as np
from benchmark import MODES, order

DATA = Path(__file__).resolve().parents[2] / "benchmarks" / "free-generation"
TASKS = ("ru", "en", "python")

def load(path):
    return json.loads(path.read_bytes())

def checks(raw, inputs, logs):
    assert len(raw) == 294 and len(inputs) == 7
    seen = set()
    with tarfile.open(logs) as archive:
        assert sum(entry.isfile() for entry in archive) == 49
        for b in inputs:
            block = b["block"]
            for pos, mode in enumerate(order(block)):
                subset = [r for r in raw if r["block"] == block and r["mode"] == mode]
                assert len(subset) == len(b["items"]) == 6
                trace = archive.extractfile(f"servers/{block}-{mode}.log").read().decode()
                timings = re.findall(r"(?<!prompt )eval time =\s+([.0-9]+) ms /\s*(\d+) tokens", trace)
                assert len(timings) == 7
                if mode != "ar":
                    counts_logged = re.findall(r"\(\s*(\d+) accepted /\s*(\d+) generated\)",trace)
                    assert [(int(a),int(p)) for a,p in counts_logged[1:]] == [(r["accepted"],r["proposed"]) for r in subset]
                for item, row, (ms, n) in zip(b["items"], subset, timings[1:], strict=True):
                    key = (item["task"], item["id"], mode)
                    assert key not in seen
                    seen.add(key)
                    assert row["position"] == pos and (row["task"], row["id"]) == key[:2]
                    clock = row["timings"]
                    assert clock["prompt_n"] == len(item["ids"]) and clock["cache_n"] == 0
                    assert row["concurrent"] == row["submitted"] == 1
                    assert int(n) == clock["predicted_n"] == len(row["tokens"]) and 1 <= int(n) <= 192
                    assert abs(float(ms) - clock["predicted_ms"]) < .0051
                    assert row["native_stop"] in ("eos", "limit")
                    assert (row["tokens"][-1] in row["eos_ids"]) == (row["native_stop"] == "eos")
                    assert row["native_stop"] == "eos" or len(row["tokens"]) == 192
                    assert row["seconds"] > 0 and clock["predicted_ms"] > 0

def counts(rows):
    return np.array([sum(r["timings"]["predicted_n"]-1 for r in rows),
                     sum(r["timings"]["predicted_ms"] for r in rows)/1000])

def analyze(data):
    raw = [json.loads(line) for line in (data/"rows.jsonl").read_text().splitlines()]
    inputs = load(DATA/"inputs.json")
    checks(raw, inputs, data/"server-logs.tar.gz")
    ar = {(r["task"], r["id"]):r for r in raw if r["mode"] == "ar"}
    mismatches = []
    for r in raw:
        ref = ar[r["task"],r["id"]]
        if (r["tokens"],r["native_stop"]) != (ref["tokens"],ref["native_stop"]):
            mismatches.append([r["mode"], r["task"], r["id"]])
    draws = np.random.default_rng(20261203).integers(0,7,(20000,7))
    stats, contrasts, boot, coverage, examples = {}, {}, {}, {}, {}
    vocab = {m:set(ids) for m,ids in json.loads(gzip.decompress((data/"head-ids.json.gz").read_bytes())).items()}
    assert all(len(ids) == 8192 for ids in vocab.values())
    for task in TASKS:
        stats[task], contrasts[task], boot[task] = {}, {}, {}
        refs = [r for r in ar.values() if r["task"] == task]
        content = [token for r in refs for token in r["tokens"][:r["content_tokens"]]]
        coverage[task] = {"positions":len(content),"covered":{m:sum(t in ids for t in content) for m,ids in vocab.items()}}
        for m in MODES:
            subset = [r for r in raw if r["mode"]==m and r["task"]==task]
            assert len(subset)==14 and len({r["id"] for r in subset})==14
            vals = np.array([counts([r for r in subset if r["block"]==b]) for b in range(7)])
            n, seconds = vals.sum(axis=0)
            t = vals[draws].sum(axis=1)
            boot[task][m] = t[:,0]/t[:,1]
            stats[task][m] = dict(n=14,counted_tokens=int(n),decode_s=seconds,tps=n/seconds,
                mean_request_s=sum(r["seconds"] for r in subset)/14,
                accepted=sum(r["accepted"] for r in subset),proposed=sum(r["proposed"] for r in subset),
                eos=sum(r["native_stop"]=="eos" for r in subset))
        pairs = [(m,"stock") for m in MODES if m!="stock"] + [("py_en","python"),("py_en","en")]
        for m,c in pairs:
            left={r["id"]:r for r in raw if r["mode"]==m and r["task"]==task}
            right={r["id"]:r for r in raw if r["mode"]==c and r["task"]==task}
            wins=sum(np.divide(*counts([left[i]]))>np.divide(*counts([right[i]])) for i in left)
            contrasts[task][m+"/"+c] = dict(faster_prompts=int(wins),ratio=stats[task][m]["tps"]/stats[task][c]["tps"],
                ci95=np.quantile(boot[task][m]/boot[task][c],[.025,.975]).tolist())
    lang = {}
    for m in ("ru","gazeta"):
        diff = (boot["ru"][m]/boot["ru"]["stock"])/(boot["en"][m]/boot["en"]["stock"])
        lang[m] = dict(ratio=contrasts["ru"][m+"/stock"]["ratio"]/contrasts["en"][m+"/stock"]["ratio"],
                       ci95=np.quantile(diff,[.025,.975]).tolist())
    for (task, name), r in ar.items():
        if task=="python":continue
        chars=r["text"]
        cyr=sum('а' <= ch.casefold() <= 'я' or ch.casefold()=='ё' for ch in chars)
        lat=sum('a' <= ch.lower() <= 'z' for ch in chars)
        examples[task+"/"+name]=dict(cyrillic=cyr,latin=lat,target_script_share=(cyr if task=="ru" else lat)/max(1,cyr+lat))
    return dict(stats=stats,comparisons=contrasts,language_interaction=lang,coverage=coverage,
                script_check=examples,ar_comparisons=252,mismatches=mismatches,bootstrap_unit="block",draws=20000,seed=20261203)

if __name__=="__main__":
    print(json.dumps(analyze(Path(sys.argv[1]) if len(sys.argv)>1 else DATA/"data"),indent=2,ensure_ascii=False))
