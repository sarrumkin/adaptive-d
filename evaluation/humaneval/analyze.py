"""Audit HumanEval responses and recompute paired estimates without loading a model."""
import argparse
from collections import Counter, defaultdict
import gzip
from itertools import pairwise
import json
import math
from pathlib import Path

from ..comparisons import paired, resample, summarize_method
from ..traces import HEADS, ROUTED
from .design import METHODS, schedule
from .panel import BLOCKS, PANELS, in_panel, index
from .replication import LFM_METHODS, extra_masks, lfm_index


def check_response(row):
    t, tokens, mode = row["timings"], row["tokens"], row["mode"]
    where = (row["rep"], row["id"], mode)
    if (row["slot"] != 0 or t["cache_n"] != 0 or not 1 <= len(tokens) <= 128
            or t["predicted_n"] != len(tokens) or any(type(i) is not int or i < 0 for i in tokens)
            or row["stop"] not in ("eos", "limit") or (row["stop"] == "limit" and len(tokens) != 128)):
        raise ValueError(f"Inconsistent server response at {where}")
    ms = t["predicted_ms"]
    if (not math.isfinite(ms) or ms < 0 or (ms == 0 and len(tokens) > 1)
            or not math.isfinite(row["wall_s"]) or row["wall_s"] <= 0):
        raise ValueError(f"Bad measurement at {where}")
    proposed, accepted = t.get("draft_n", 0), t.get("draft_n_accepted", 0)
    rounds, k = t.get("draft_rounds", 0), t.get("draft_max_actual")
    # Some stock servers only expose the totals for proposed and accepted tokens.
    if (not 0 <= accepted <= proposed or not 0 <= rounds <= proposed or (mode == "ar" and proposed)
            or (k is not None and "draft_rounds" in t and proposed > rounds * k)):
        raise ValueError(f"Inconsistent draft counts at {where}")
    heads = row["heads"]
    if (len(heads) != (rounds if mode in HEADS + ROUTED else 0)
            or any(type(h) is not int or not 0 <= h < len(HEADS) for h in heads)
            or (mode in HEADS and any(h != HEADS.index(mode) for h in heads))
            or (mode == "once" and len(set(heads)) > 1)):
        raise ValueError(f"Inconsistent vocabulary choices at {where}")


def check_design(rows, methods, panel):
    """Match every request to the frozen inputs, including unequal block sizes."""
    blocks = defaultdict(list)
    for prompt in panel:
        blocks[int(prompt["block"])].append(prompt)
    if len({p["id"] for p in panel}) != 164 or len(panel) != 164 or set(blocks) != set(range(BLOCKS)):
        raise ValueError("Incomplete or duplicated HumanEval panel")
    plan = ((job, p) for job in schedule(methods) for p in blocks[job[2]])
    for row, (job, p) in zip(rows, plan, strict=True):
        if (row["split"], row["rep"], row["block"], row["mode"]) != job:
            raise ValueError(f"Unexpected execution order, expected {job}")
        if ((row["id"], row["position"], row["family"], row["timings"]["prompt_n"]) !=
                (p["id"], int(p["position"]), "code", int(p["input_tokens"]))):
            raise ValueError(f"Unexpected input at {job}, expected {p['id']}")
        check_response(row)


def summarize(rows, ar):
    result = summarize_method(rows, ar)
    limits = Counter(r["rep"] for r in rows if r["stop"] == "limit")
    result.update(limits=limits.total(), limit_rate=limits.total() / len(rows),
                  limits_by_pass=[limits[0], limits[1]])
    if rows[0]["mode"] in HEADS + ROUTED:
        choices = Counter(h for row in rows for h in row["heads"])
        # A first choice in a fresh request is never a switch.
        switches = [sum(a != b for a, b in pairwise(r["heads"])) for r in rows]
        transitions = sum(max(0, len(r["heads"]) - 1) for r in rows)
        switched = sum(n > 0 for n in switches)
        result.update(choices={name: choices[i] for i, name in enumerate(HEADS)},
                      switches=sum(switches), switched_responses=switched,
                      switched_response_rate=switched / len(rows),
                      switch_rate=sum(switches) / transitions if transitions else None)
    return result


def analyze(rows, methods=METHODS, panel=None, *, extra=False):
    panel = index() if panel is None else panel
    check_design(rows, methods, panel)
    draws = resample(BLOCKS)
    result = {}
    masks = {name: {p["id"] for p in panel if in_panel(p["history"], name)} for name in PANELS}
    if extra:
        for name, ids in extra_masks().items():
            if name == "common" or "full" in methods:
                masks[name] = ids
    for name, ids in masks.items():
        groups = {m: [] for m in methods}
        for r in rows:
            if r["id"] in ids:
                groups[r["mode"]].append(r)
        result[name] = dict(
            tasks=len(ids),
            methods={m: summarize(g, groups["ar"]) for m, g in groups.items()},
            contrasts={m: paired(groups["round"], g, draws) for m, g in groups.items() if m != "round"},
        )
    return result


def replay(folder, extra=False):
    path = folder / "lfm-panel.json"
    methods, panel = METHODS, index()
    if path.exists():
        methods, panel = LFM_METHODS, json.loads(path.read_bytes())
        for p, r in zip(panel, lfm_index(), strict=True):
            if any(p[k] != v for k, v in r.items()):
                raise ValueError(f"Unexpected LFM panel row {p['id']}")
    with gzip.open(folder / "responses.jsonl.gz", "rt") as stream:
        return analyze([json.loads(line) for line in stream], methods, panel, extra=extra)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--extra", action="store_true", help="Also include cross-model and v2.0 masks")
    args = parser.parse_args()
    print(json.dumps(replay(args.folder, args.extra), indent=2, allow_nan=False))
