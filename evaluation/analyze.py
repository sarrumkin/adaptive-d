"""Recompute the Qwen results from portable response records and per-round choices."""
import argparse
from collections import Counter, defaultdict
import gzip
import json
from pathlib import Path
import zipfile

import numpy as np

from src import QWEN_ARTIFACTS

from .comparisons import analyze_panel, paired, resample, RESAMPLES, SEED
from .design import DSPARK_RESULTS, ROOT, read, save, select, sha
from .engine import tps
from .evidence import check_lineage, check_rows, panel_index
from .traces import EVENT, HEADS, ROUTED, check_trace, vocabulary_ids


def responses(root, stage):
    folder = root / stage
    with gzip.open(folder / "responses.jsonl.gz", "rt") as stream:
        rows = [json.loads(line) for line in stream]
    summary = read(folder / "summary.json")
    if summary["completed"] != len(rows) or summary["planned"] != len(rows):
        raise ValueError(f"{stage} is incomplete")
    for mode, expected in summary["scores"].items():
        sample = [r for r in rows if r["mode"] == mode and (stage == "verify" or r["split"] != "dev")]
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


def rounds_for(root, split, rows, servers, vocab, policy, first_actions=None):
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
                if row["mode"] == "once" and np.any(ev["decision_us"][1:]):
                    raise ValueError(f"Once recomputed its decision in {tag}")
                if first_actions is not None and row["mode"] in ROUTED and len(ev):
                    first_actions[row["rep"], row["id"]][row["mode"]] = ev[0].copy()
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


def compare_first_actions(first_actions):
    """Only the argmax range should change between policies at an identical anchor."""
    compared, largest = 0, 0.0
    for key, group in first_actions.items():
        if set(group) != set(ROUTED):
            raise ValueError(f"Incomplete first round for {key}")
        base = group["round"]
        once = group["once"]
        if base["chosen"] != once["chosen"] or not np.array_equal(base["ids"], once["ids"]):
            raise ValueError(f"Once and Round disagree before their first draft for {key}")
        for event in group.values():
            if base["anchor"] != event["anchor"] or base["pos"] != event["pos"]:
                raise ValueError(f"Different first anchors for {key}")
            largest = max(largest, float(np.max(np.abs(base["score"] - event["score"]))))
        compared += 1
    if largest > 2e-5:
        raise ValueError(f"Different utilities on the same initial prefix, maximum gap {largest}")
    return dict(compared=compared, max_abs=largest)


def decisions(root, split, rows, servers, vocab, policy, scores):
    counts = Counter(r["mode"] for r in rows if r["mode"] in ROUTED)
    observed = {mode: dict(rounds=0, switches=0, switched_responses=0,
                           choices=Counter(), by_family=defaultdict(Counter),
                           by_workload=defaultdict(Counter), accepted=Counter(),
                           decision_us=0.0, responses=n, no_draft=n)
                for mode, n in counts.items()}
    sections = {(r["mode"], r["id"]): r.get("segments") for r in scores}
    regions = defaultdict(Counter)
    examples = defaultdict(list)
    first = defaultdict(dict)
    previous = None
    for row, event in rounds_for(root, split, rows, servers, vocab, policy, first):
        mode, head = row["mode"], event["head"]
        if mode not in ROUTED:
            continue
        stat = observed[mode]
        if event["round"] == 0:
            previous, switched = None, False
            stat["no_draft"] -= 1
        if previous is not None and head != previous:
            stat["switches"] += 1
            if not switched:
                stat["switched_responses"] += 1
                switched = True
        previous = head
        stat["choices"][head] += 1
        stat["by_family"][row["family"]][head] += 1
        # Source IDs are used only after generation to separate language directions.
        stat["by_workload"][row["id"].partition("/")[0]][head] += 1
        stat["accepted"][head] += event["accepted"]
        stat["decision_us"] += event["decision_us"]
        stat["rounds"] += 1
        if sections and split == "mixed" and row["rep"] == 0 and mode == "round":
            segments = sections.get((mode, row["id"])) or {}
            part = next((name for name, (start, end) in segments.items()
                         if start <= event["anchor"] + 1 < end), "unclassified")
            regions[part][head] += 1
            examples[row["id"]].append(dict(**event, section=part))
    for mode, stat in observed.items():
        stat["mean_decision_us_per_round"] = (stat["decision_us"] / stat["rounds"]
                                              if stat["rounds"] else None)
        if mode == "once" and stat["switches"]:
            raise ValueError("Once changed vocabulary inside a response")
    return observed, regions, examples, compare_first_actions(first)


def check_inputs(work, split, rows):
    prompts = read(work / "inputs" / f"{split}.json")
    refs = read(work / "inputs" / f"{split}-refs.json")
    ids = {p["id"]: p for p in prompts}
    for r in rows:
        src = ids[r["id"]]
        assert all(src[k] == r[k] for k in ("block", "position", "family"))
        assert r["timings"]["prompt_n"] == len(src["tokens"])
    return prompts, refs


def score_responses(work, split, rows, save_dir):
    from tokenizers import Tokenizer
    from .quality import evaluate

    prompts, refs = check_inputs(work, split, rows)
    tokenizer = Tokenizer.from_file(str(work / "models/tokenizer/tokenizer.json"))
    scores = evaluate([r for r in rows if r["rep"] == 0], prompts, refs, tokenizer)
    save_dir.mkdir(parents=True, exist_ok=True)
    records = "".join(json.dumps(r, separators=(",", ":"), ensure_ascii=False) + "\n" for r in scores)
    (save_dir / "quality.jsonl.gz").write_bytes(gzip.compress(records.encode(), mtime=0))
    return scores


def panel(root, work, split, selected, index, vocab, policy, out, *, timing_only):
    rows, servers = responses(root, split)
    check_rows(rows, split, selected, index)
    result = analyze_panel(rows, split, selected)
    result["mean_startup_s"] = float(np.mean([s["startup_s"] for s in servers.values()]))
    result["mean_warmup_s"] = float(np.mean([s["warm"]["wall_s"] for s in servers.values()]))
    scores = []
    if not timing_only:
        from .quality import summarize
        scores = score_responses(work, split, rows, out / split)
        result["quality"] = summarize(scores)
    stats, sections, examples, first = decisions(root, split, rows, servers, vocab, policy, scores)
    result["routing"] = stats
    result["first_decisions"] = first
    if split == "mixed" and scores:
        result["section_choices"] = sections
        save(out / split / "rounds.json", examples)
    return result


def calibration(root, selection, index, vocab, policy):
    """Report tuning checks separately. The live policy is tested after fitting."""
    chosen = selection["selected"]
    grid, _ = responses(root, "calibrate")
    check_rows(grid, "calibrate", chosen, index)
    if select(grid) != selection:
        raise ValueError("Calibration could not be reproduced")
    live, servers = responses(root, "train")
    check_rows(live, "train", chosen, index)
    rows = [r for r in live if r["split"] == "cal"]
    stats, _, _, first = decisions(root, "train", rows, servers, vocab, policy, [])

    def compare(rows, left, right):
        sample = [r for r in rows if r["split"] == "cal"]
        return paired([r for r in sample if r["mode"] == left],
                      [r for r in sample if r["mode"] == right], resample(6))

    return dict(first_decisions=first, routing=stats, full_vs_stock=compare(grid, "full", "dspark-4"),
                round_vs_fixed=compare(live, "round", chosen["fixed"]),
                round_vs_once=compare(live, "round", "once"),
                round_vs_general=compare(live, "round", "general"))


def analyze(root, work, out, splits, *, timing_only=False):
    if not __debug__:
        raise RuntimeError("Run with assertions enabled to audit the round records")
    index = panel_index(root)
    selection = read(root / "calibrate/selection.json")
    model = read(root / "train/model.json")
    chosen = selection["selected"]
    hashes = check_lineage(root, selection, model, splits)
    for step in ("verify", "teacher"):
        check_rows(responses(root, step)[0], step, chosen, index)
    if not timing_only:
        for file, digest in read(ROOT / "evaluation/data/manifest.json")["inputs"].items():
            if sha(work / "inputs" / file) != digest:
                raise ValueError(f"Unexpected panel input {file}")
        tokenizer = "models/tokenizer/tokenizer.json"
        if sha(work / tokenizer) != hashes[tokenizer]:
            raise ValueError("Tokenizer differs from the one used during generation")
    for name in HEADS[1:]:
        filename = f"vocabularies/{name}.i32"
        if sha(QWEN_ARTIFACTS / filename) != hashes[filename]:
            raise ValueError(f"The recorded policy used different IDs for {name}")
    vocab = vocabulary_ids(QWEN_ARTIFACTS)
    cal = calibration(root, selection, index, vocab, model["policy"])
    data = dict(seed=SEED, resamples=RESAMPLES, selected=chosen, policy=model["policy"], calibration=cal)
    print("calibration", "Round vs", chosen["fixed"], cal["round_vs_fixed"])
    out.mkdir(parents=True, exist_ok=True)
    for split in splits:
        data[split] = panel(root, work, split, chosen, index, vocab, model["policy"], out,
                            timing_only=timing_only)
        print(split, "Round vs", chosen["fixed"], data[split]["contrasts"][0])
    save(out / ("timing.json" if timing_only else "summary.json"), data)
    return data


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=DSPARK_RESULTS / "data")
    parser.add_argument("--work", type=Path, default=ROOT / "build/qwen")
    parser.add_argument("--out", type=Path, default=ROOT / "build/analysis")
    parser.add_argument("--splits", nargs="+", choices=("test", "mixed"), default=["test", "mixed"])
    parser.add_argument("--timing-only", action="store_true",
                        help="Audit timing, IDs, stop reasons and decisions with NumPy alone")
    args = parser.parse_args()
    analyze(args.data, args.work, args.out, args.splits, timing_only=args.timing_only)


if __name__ == "__main__":
    main()
