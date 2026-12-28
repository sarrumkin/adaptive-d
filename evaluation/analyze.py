"""Recompute the Qwen results from portable response records and per-round choices."""
import argparse
from collections import Counter, defaultdict
import gzip
import json
from pathlib import Path
import zipfile

import numpy as np

from .comparisons import analyze_panel, RESAMPLES, SEED
from .design import ROOT, read, save, select, sha
from .engine import tps
from .traces import EVENT, HEADS, ROUTED, check_trace, vocabulary_ids


def responses(root, stage):
    folder = root / stage
    with gzip.open(folder / "responses.jsonl.gz", "rt") as stream:
        rows = [json.loads(line) for line in stream]
    summary = read(folder / "summary.json")
    if summary["completed"] != len(rows) or summary["planned"] != len(rows):
        raise ValueError(f"{stage} is incomplete")
    for mode, expected in summary["scores"].items():
        sample = [r for r in rows if r["mode"] == mode and r["split"] != "dev"]
        if len(sample) != expected["n"] or abs(tps(sample) - expected["tps"]) > 1e-8:
            raise ValueError(f"Bad throughput in {stage}/{mode}")
    with gzip.open(folder / "servers.json.gz", "rt") as f:
        servers = {s["tag"]: s for s in json.load(f) if s["included"]}
    observed = Counter(r["tag"] for r in rows)
    if observed != {k: v["responses"] for k, v in servers.items()}:
        raise ValueError(f"Server logs do not cover {stage}")
    for meta in servers.values():
        for key in ("before", "after"):
            if not meta[key]["ac"] or meta[key]["cpu_limit"] < 100 or meta[key]["pressure"] >= 4:
                raise ValueError(f"An excluded resource condition was retained in {stage}")
    return rows, servers


def rounds_for(root, split, rows, servers, vocab, policy):
    """Match events back to request boundaries, excluding warm-up and failed attempts."""
    by_tag = defaultdict(list)
    for r in rows:
        if r["mode"] in HEADS + ROUTED:
            by_tag[r["tag"]].append(r)
    with zipfile.ZipFile(root / split / "rounds.zip") as archive:
        for tag, batch in by_tag.items():
            first = batch[0]
            stream = np.frombuffer(archive.read(tag + ".events"), dtype=EVENT)
            check_trace(stream, first["mode"], [servers[tag]["warm"], *batch], vocab)
            for i, row in enumerate(batch, 1):
                ev = stream[stream["request"] == i]
                pos = ev["pos"] - row["timings"]["prompt_n"]
                # Each nonterminal round emits A proposals and one target token.
                # Recover the last A from the server total rather than guessing at EOS.
                accepted = np.diff(pos) - 1
                last = row["timings"].get("draft_n_accepted", 0) - int(accepted.sum())
                if len(ev):
                    assert 0 <= last <= 4, (tag, row["id"], last)
                    accepted = np.append(accepted, last)
                else:
                    assert last == 0
                price = np.asarray(policy["prices_ms"])
                for j, event in enumerate(ev):
                    h = int(event["chosen"])
                    offset = int(pos[j])
                    n = int(accepted[j])
                    observed = row["tokens"][offset+1:offset+1+n]
                    assert observed == event["ids"][h, :len(observed)].tolist()
                    length = None
                    if row["mode"] in ROUTED:
                        length = float(event["score"][h] + policy["lambda"] * price[h] - 1)
                    yield row, dict(round=j, anchor=offset, head=HEADS[h], accepted=n,
                                    expected=length, decision_us=float(event["decision_us"]))


def decisions(root, split, rows, servers, vocab, policy, scores):
    observed = {r["mode"]: dict(rounds=0, switches=0, switched_responses=0,
                                  choices=Counter(), by_family=defaultdict(Counter),
                                  accepted=Counter(), decision_us=0.0, responses=0)
                for r in rows if r["mode"] in ROUTED}
    sections = {(r["mode"], r["id"]): r.get("segments") for r in scores}
    regions = defaultdict(Counter)
    examples = defaultdict(list)
    previous = None
    for row, event in rounds_for(root, split, rows, servers, vocab, policy):
        mode, head = row["mode"], event["head"]
        if mode not in ROUTED:
            continue
        stat = observed[mode]
        if event["round"] == 0:
            previous, switched = None, False
            stat["responses"] += 1
        if previous is not None and head != previous:
            stat["switches"] += 1
            if not switched:
                stat["switched_responses"] += 1
                switched = True
        previous = head
        stat["choices"][head] += 1
        stat["by_family"][row["family"]][head] += 1
        stat["accepted"][head] += event["accepted"]
        stat["decision_us"] += event["decision_us"]
        stat["rounds"] += 1
        if split == "mixed" and row["rep"] == 0 and mode == "round":
            segments = sections.get((mode, row["id"])) or {}
            part = next((name for name, (start, end) in segments.items()
                         if start <= event["anchor"] + 1 < end), "unclassified")
            regions[part][head] += 1
            examples[row["id"]].append(dict(**event, section=part))
    for mode, stat in observed.items():
        stat["mean_decision_us_per_round"] = stat["decision_us"] / stat["rounds"]
        if mode == "once" and stat["switches"]:
            raise ValueError("Once changed vocabulary inside a response")
    return observed, regions, examples


def check_inputs(work, split, rows):
    prompts = read(work / "inputs" / f"{split}.json")
    refs = read(work / "inputs" / f"{split}-refs.json")
    ids = {p["id"]: p for p in prompts}
    for r in rows:
        src = ids[r["id"]]
        assert all(src[k] == r[k] for k in ("block", "position", "family"))
        assert r["timings"]["prompt_n"] == len(src["tokens"])
    return prompts, refs


def panel(root, work, split, selection, policy, out):
    from tokenizers import Tokenizer
    from .quality import evaluate, summarize

    rows, servers = responses(root, split)
    result = analyze_panel(rows, split, selection["selected"])
    result["mean_startup_s"] = float(np.mean([s["startup_s"] for s in servers.values()]))
    result["mean_warmup_s"] = float(np.mean([s["warm"]["wall_s"] for s in servers.values()]))
    prompts, refs = check_inputs(work, split, rows)
    tokenizer = Tokenizer.from_file(str(work / "models/tokenizer/tokenizer.json"))
    scores = evaluate([r for r in rows if r["rep"] == 0], prompts, refs, tokenizer)
    result["quality"] = summarize(scores)
    save_dir = out / split
    save_dir.mkdir(parents=True, exist_ok=True)
    records = "".join(json.dumps(r, separators=(",", ":"), ensure_ascii=False) + "\n" for r in scores)
    (save_dir / "quality.jsonl.gz").write_bytes(gzip.compress(records.encode(), mtime=0))
    stats, sections, examples = decisions(root, split, rows, servers, vocabulary_ids(work), policy, scores)
    result["routing"] = stats
    if split == "mixed":
        result["section_choices"] = sections
        save(save_dir / "rounds.json", examples)
    return result


def analyze(root, work, out, splits):
    manifest = read(ROOT / "evaluation/data/manifest.json")["inputs"]
    for file, digest in manifest.items():
        if sha(work / "inputs" / file) != digest:
            raise ValueError(f"Unexpected panel input {file}")
    selection = read(root / "calibrate/selection.json")
    if select(responses(root, "calibrate")[0]) != selection:
        raise ValueError("Calibration could not be reproduced")
    model = read(root / "train/model.json")
    chosen = selection["selected"]
    data = dict(seed=SEED, resamples=RESAMPLES, selected=chosen, policy=model["policy"])
    for split in splits:
        stage = read(root / split / "stage.json")
        assert stage["dependencies"]["router.bin"]["sha256"] == model["weights_sha256"]
        assert stage["inputs"][f"{split}.json"] == manifest[f"{split}.json"]
        assert stage["dependencies"]["selection.json"]["sha256"] == sha(root / "calibrate/selection.json")
        data[split] = panel(root, work, split, selection, model["policy"], out)
        print(split, "Round vs", chosen["fixed"], data[split]["contrasts"][0])
    save(out / "summary.json", data)
    return data


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=ROOT / "results/data")
    parser.add_argument("--work", type=Path, default=ROOT / "build/qwen")
    parser.add_argument("--out", type=Path, default=ROOT / "build/analysis")
    parser.add_argument("--splits", nargs="+", choices=("test", "mixed"), default=["test", "mixed"])
    args = parser.parse_args()
    analyze(args.data, args.work, args.out, args.splits)


if __name__ == "__main__":
    main()
