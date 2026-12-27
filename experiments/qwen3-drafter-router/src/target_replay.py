"""Replay a common verified prefix with serial or grouped evaluation on the target alone."""
import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path
import subprocess

import numpy as np

from analyze import divergence, same
from audit import events_for, tag
from evidence import DATA, ROOT, read, rows_for
from fetch import sha
from traces import K, V

VARIANTS = ("SS", "SG", "GS", "GG", "GG_alt")


def history(row, events, index):
    """Truncate the archived draft calls at the output row predicting token index (0-based)."""
    t = row["timings"]
    outputs = row["tokens"]
    offsets = (events["pos"] - t["prompt_n"]).tolist()
    # Leave room for the sampled token. Remaining budget after output offset b is 127 - b.
    widths = [min(K, 126 - b) for b in offsets]
    assert sum(widths) == t.get("draft_n", 0) and all(0 < n <= K for n in widths)
    if not offsets or index <= 0 or index > offsets[-1] + widths[-1] + 1:
        return None
    groups = []
    for i, (start, width, e) in enumerate(zip(offsets, widths, events)):
        if start >= index:
            break
        end = min(index, offsets[i+1]) if i+1 < len(offsets) else index
        values = [int(e["anchor"]), *e["ids"][e["chosen"], :width].tolist()]
        kept = end - start
        assert 1 <= kept <= len(values) and values[:kept] == outputs[start:end]
        groups.append([kept, values])
    assert [v for k, ids in groups for v in ids[:k]] == outputs[:index]
    return groups


def select(cases):
    """One traced disagreement per prompt. Selection never uses probabilities or speeds."""
    by_split = defaultdict(list)
    for case in cases:
        by_split[case["split"]].append(case["id"])
    found, excluded = [], []
    for split, ids in by_split.items():
        rows = rows_for(split)
        traces = events_for(split)
        ref = {(r["id"], r["rep"]): r for r in rows if r["mode"] == "ar"}
        for ident in ids:
            candidates = [r for r in rows if r["id"] == ident and r["mode"] in ("adaptive", "fixed-32768")
                          and not same(r, ref[ident, r["rep"]])]
            if not candidates:
                excluded.append([split, ident, "no divergent traced mode"])
                continue
            row = min(candidates, key=lambda x: (x["mode"] == "adaptive", x["rep"]))
            ar = ref[ident, row["rep"]]
            index = divergence(ar, row)
            if index is None or index >= min(len(ar["tokens"]), len(row["tokens"])):
                excluded.append([split, ident, "stop or length only"])
                continue
            tape = traces[tag(row)]
            ev = tape[tape["request"] == row["position"]+1]
            for role, pos in (("difference", index), ("preceding", index-1)):
                groups = history(row, ev, pos)
                if groups is None:
                    excluded.append([split, ident, "missing common prefix or batch for " + role])
                    continue
                assert ar["tokens"][:pos] == row["tokens"][:pos]
                found.append(dict(split=split, id=ident, rep=row["rep"], mode=row["mode"],
                                  index=pos, role=role, ar=ar["tokens"][pos], draft=row["tokens"][pos],
                                  prompt_n=row["timings"]["prompt_n"], groups=groups))
    return dict(variants=list(VARIANTS), cases=found, exclusions=excluded)


def grouping(groups, variant):
    """Until the queried score the retained ID sequence must be identical for all variants."""
    assert variant in VARIANTS
    out = []
    for i, (keep, values) in enumerate(groups):
        last = i == len(groups)-1
        if variant[int(last)] == "S":
            out.extend([1, [x]] for x in values[:keep])
        elif last and variant == "GG_alt":
            out.append([keep, values[:keep] + [(v+1) % 151643 for v in values[keep:]]])
        else:
            out.append([keep, values])
    assert [v for n, ids in out for v in ids[:n]] == [v for k, seq in groups for v in seq[:k]]
    return out


def encode(plan, work, cfg):
    prompts = {}
    for split, checksum in cfg["input_sha256"].items():
        path = work / "inputs" / (split + ".json")
        assert sha(path) == checksum
        prompts.update({(split, r["id"]): r["tokens"] for r in read(path)})
    stream = [len(plan["cases"]) * len(VARIANTS)]
    for case in plan["cases"]:
        prompt = prompts[case["split"], case["id"]]
        assert len(prompt) == case["prompt_n"]
        for variant in VARIANTS:
            calls = [[len(prompt), prompt], *grouping(case["groups"], variant)]
            assert sum(k for k, _ in calls) == len(prompt) + case["index"]
            stream.append(len(calls))
            for keep, tokens in calls:
                stream.extend([len(tokens), keep, *tokens])
    return (" ".join(map(str, stream)) + "\n").encode()


def run(work, cfg, out):
    """Called after the last server has terminated. Timings are intentionally unused."""
    from engine import TARGET, ready
    assert cfg["stage"] == "probe" and sha(DATA / "replay.json") == cfg["replay_sha256"]
    plan = read(DATA / "replay.json")
    assert plan["variants"] == list(VARIANTS)
    assert plan["cases"]
    payload = encode(plan, work, cfg)
    binary, raw = out / "target-only", out / "target.f32"
    tree = work / "patched"
    lib = work / cfg["build"] / "bin"
    cmd = ["c++", "-std=c++17", "-O2", "-I", str(tree/"include"), "-I", str(tree/"ggml/include"),
           str(ROOT/"engine/replay.cpp"), "-L", str(lib), "-Wl,-rpath," + str(lib), "-lllama", "-lggml",
           "-lggml-base", "-o", str(binary)]
    subprocess.run(cmd, check=True)
    ready()
    with (out / "target.log").open("wb") as stream:
        subprocess.run([binary, work / "models" / TARGET, raw], input=payload, stdout=stream, stderr=stream,
                       check=True, timeout=3600)
    logits = np.fromfile(raw, dtype="<f4").reshape(len(plan["cases"]), len(VARIANTS), V)
    assert np.isfinite(logits).all()
    np.savez_compressed(out / "target.npz", logits=logits)
    meta = dict(vectors=len(plan["cases"])*len(VARIANTS), payload_sha256=hashlib.sha256(payload).hexdigest(),
                binary_sha256=sha(binary), source_sha256=sha(ROOT / "engine/replay.cpp"),
                logits_sha256=sha(raw), shape=list(logits.shape),
                compiler=subprocess.check_output(["c++", "--version"], text=True).splitlines()[0],
                command=[s.replace(str(ROOT), "$SOURCE").replace(str(work), "$WORK") for s in cmd])
    (out / "target.json").write_text(json.dumps(meta, indent=2) + "\n")
    print("target-only diagnostic", meta["vectors"], "vectors, all logits finite")


def summarize():
    from probe import examples
    stored = DATA / "probe-extended"
    cfg = read(stored / "stage.json")
    plan = select(examples(("cal", "replication")))
    assert plan == read(DATA / "replay.json") and sha(DATA / "replay.json") == cfg["replay_sha256"]
    meta = read(stored / "target.json")
    logits = np.load(stored / "target.npz", allow_pickle=False)["logits"]
    assert meta["shape"] == list(logits.shape) == [len(plan["cases"]), len(VARIANTS), V]
    assert hashlib.sha256(logits.tobytes()).hexdigest() == meta["logits_sha256"]
    assert meta["source_sha256"] == sha(ROOT / "engine/replay.cpp")
    assert np.isfinite(logits).all()
    results = []
    for item, matrix in zip(plan["cases"], logits):
        scores = {}
        for variant, values in zip(VARIANTS, matrix):
            ids = np.argsort(-values, kind="stable")[:3]
            scores[variant] = dict(ids=ids.tolist(), logits=values[ids].tolist(),
                                   gap=float(values[ids[0]]) - float(values[ids[1]]))
        keep, tokens = item["groups"][-1]
        leaders = {v: s["ids"][0] for v, s in scores.items()}
        results.append(dict(**{k: v for k, v in item.items() if k != "groups"},
                            groups=len(item["groups"]), width=len(tokens), row=keep-1, scores=scores,
                            leaders=leaders, ss_ar=leaders["SS"] == item["ar"],
                            gg_draft=leaders["GG"] == item["draft"], suffix=len(tokens)-keep,
                            suffix_max_abs=float(abs(matrix[3]-matrix[4]).max()),
                            ss_gg_max_abs=float(abs(matrix[0]-matrix[3]).max())))
    return dict(cases=results, exclusions=plan["exclusions"])


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--plan", type=Path, help="Build a trace manifest, without running a model")
    args = cli.parse_args()
    if args.plan:
        from probe import examples
        obj = select(examples(("cal", "replication")))
        args.plan.write_text(json.dumps(obj, indent=2, allow_nan=False) + "\n")
        print(len(obj["cases"]), "positions, excluded", obj["exclusions"])
    else:
        obj = summarize()
        (ROOT / "analysis/target.json").write_text(json.dumps(obj, indent=2, allow_nan=False) + "\n")
        for r in obj["cases"]:
            print(r["id"], r["index"]+1, r["role"], r["ar"], r["draft"], r["leaders"], r["suffix_max_abs"])
