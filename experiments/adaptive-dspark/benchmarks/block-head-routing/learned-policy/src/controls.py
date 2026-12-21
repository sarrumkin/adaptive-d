"""Recompute the live calibration denominator from native response records (stdlib)."""
import gzip
import json
import re
from collections import defaultdict
from statistics import mean

HEADS = ("stock", "fr32", "gazeta", "python", "spanish")
MODES = ("ar", *HEADS)
PANELS = ("public", "chat", "mixed")


def schedule():
    # Balanced Latin square, each condition follows each other condition once.
    for block in range(6):
        for slot, i in enumerate((0, 1, 5, 2, 4, 3)):
            yield block, slot, MODES[(i+block) % 6]


def native_acceptance(text):
    """One list per completion, including warm-up. Never count replay twice."""
    requests = []
    for line in text.splitlines():
        if "launch_slot_:" in line and "processing task" in line:
            requests.append([])
        match = re.search(r"\baccepted\s+(\d+)\s*/\s*(\d+) draft tokens", line)
        if match:
            a, n = map(int, match.groups())
            if "restore checkpoint" in line or "new n_tokens" in line:
                raise ValueError(f"Unexpected replay or debug trace {line}")
            assert 0 <= a <= n <= 4
            requests[-1].append([a, n])
    return requests


def check_trace(row, visits):
    t = row["timings"]
    return (len(visits) == t["draft_cycles"] and
            sum(a for a, _ in visits) == row["accepted"] and
            sum(k for _, k in visits) == row["proposed"])


def load(path):
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt") as f:
        return [json.loads(line) for line in f]


def measure(rows, references):
    assert all(r["submitted"] == r["concurrent"] == 1 for r in rows)
    assert all(r["prompt_ids"] == references[r["id"]]["prompt_ids"] for r in rows)
    assert all(r["timings"]["predicted_n"] == len(r["tokens"]) for r in rows)
    n = sum(len(r["tokens"]) - 1 for r in rows)
    ms = sum(r["timings"]["predicted_ms"] for r in rows)
    cycles = sum(r["timings"]["draft_cycles"] for r in rows)
    ids = [r["id"] for r in rows if r["tokens"] != references[r["id"]]["tokens"]]
    stops = [r["id"] for r in rows if r["native_stop"] != references[r["id"]]["native_stop"]]
    return dict(prompts=len(rows), decode_ids=n, decode_ms=ms, cycles=cycles,
                tps=1000*n/ms, ms_per_cycle=ms/cycles if cycles else None,
                wall_s=mean(r["seconds"] for r in rows), id_diff=ids, stop_diff=stops,
                valid_trace=sum(r["valid_trace"] for r in rows))


def cost(measures):
    compact = [measures[h] for h in HEADS[2:]]
    shared = sum(x["decode_ms"] for x in compact) / sum(x["cycles"] for x in compact)
    return {h: measures[h]["ms_per_cycle"] if h in HEADS[:2] else shared for h in HEADS}


def summarize(rows):
    by_mode = defaultdict(list)
    for r in rows:
        by_mode[r["mode"]].append(r)
    ar = {r["id"]: r for r in by_mode["ar"]}
    assert len(rows) == 660 and len(ar) == 110 and set(by_mode) == set(MODES)
    for m in MODES:
        assert [r["id"] for r in by_mode[m]] == list(ar)
        assert all(r["timings"]["draft_cycles"] == 0 for r in by_mode[m]) == (m == "ar")
    by_task = lambda r: r["id"].split("/")[0] if r["panel"] == "public" else r["panel"]
    groups = {"all": list(ar.values())}
    groups.update({p: [r for r in ar.values() if r["panel"] == p] for p in PANELS})
    for i in range(6):
        groups[f"block_{i}"] = [r for r in ar.values() if r["block"] == i]
        for p in PANELS:
            sub = [r for r in groups[p] if r["block"] == i]
            if sub:
                groups[f"{p}_{i}"] = sub
    for name in sorted({by_task(r) for r in groups["public"]}):
        groups["family_"+name] = [r for r in groups["public"] if by_task(r) == name]
    for i in range(2):
        groups[f"half_{i}"] = [r for r in ar.values() if r["block"]//3 == i]
    measured = {}
    for key, group in groups.items():
        ids = {x["id"] for x in group}
        measured[key] = {m: measure([r for r in rs if r["id"] in ids], ar)
                         for m, rs in by_mode.items()}
    best = {k: max(HEADS, key=lambda h: measured[k][h]["tps"]) for k in ("all", *PANELS)}
    costs = {k: cost(measured[k]) for k in ("all", *PANELS, "half_0", "half_1")}
    costs["individual"] = {h: measured["all"][h]["ms_per_cycle"] for h in HEADS}
    return dict(winners=best, cost=costs, metrics=measured)
