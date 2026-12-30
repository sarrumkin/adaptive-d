"""Cross-check raw event files and test sensitivity to repeated server sessions."""
import argparse
from collections import Counter, defaultdict
from itertools import zip_longest
import json
from pathlib import Path
import struct
from zipfile import ZipFile

import numpy as np

from src import LFM_ARTIFACTS, QWEN_ARTIFACTS
from ..comparisons import paired, resample
from ..design import DSPARK_RESULTS, ROOT, read, sha
from ..engine import tps
from ..traces import EVENT, HEADS, ROUTED, check_trace, vocabulary_ids
from .panel import HERE, index, in_panel
from .results import records, verify


def check_assets(state):
    """Compare the run manifest with the original calibration and pinned build inputs."""
    assets = state["assets"]
    if state["primary"] == "fr32":
        lock = read(DSPARK_RESULTS / "locked.json")
        for key in ("engine", "policy", "selected"):
            assert assets[key] == lock[key], key
        assert assets["weights"] == lock["weights_sha256"] == sha(QWEN_ARTIFACTS / "router/router.bin")
        calibration = DSPARK_RESULTS / "data/calibrate/selection.json"
        assert assets["calibration"] == lock["selection_sha256"] == sha(calibration)
        previous = read(DSPARK_RESULTS / "data/test/provenance.json")
        assert assets["inputs"] == {k: v for k, v in previous["input_hashes"].items()
                                    if not k.startswith("inputs/")}
        assert assets["binaries"] == previous["binaries"]
    else:
        pins = read(ROOT / "artifacts/assets.json")
        expected = {Path(pins[k]["url"]).name: pins[k]["sha256"] for k in ("target", "drafter")}
        assert assets["inputs"] == {**expected, "adaptive.bin": pins["bundle_sha256"]}
        assert assets["router"] == read(LFM_ARTIFACTS / "router/model.json")
        assert assets["revision"] == pins["source"]["url"].split("/")[-1]
        assert assets["patch_sha256"] == sha(HERE / "lfm.patch")
        assert assets["engine"] == dict(k=4, verification="l4", context=2048, batch=64, slots=1, greedy=True)
        assert "llama-server" in assets["binaries"]


def check_lfm_events(data, rows, vocabulary):
    """Validate draft IDs against the *LFM* candidate lists and the verified prefix."""
    events = iter(struct.iter_unpack("<9i", data))
    for request, row in enumerate(rows):
        offset, proposals, seen = None, (), 0
        tokens, timing = row["tokens"], row["timings"]
        for chosen in row["heads"]:
            req, pos, head, anchor, count, *draft = next(events)
            assert req == request and head == chosen and 1 <= count <= 4
            assert all(i in vocabulary[head] for i in draft)
            position = pos - timing["prompt_n"]
            assert 0 <= position < len(tokens) and tokens[position] == anchor
            if offset is None:
                assert position == 0
            else:
                matched = position - offset - 1
                assert 0 <= matched <= len(proposals)
                assert proposals[:matched] == tokens[offset + 1:position]
            offset, proposals = position, draft[:count]
            seen += count
        assert seen == timing.get("draft_n", 0)
    assert next(events, None) is None


def audit_events(folder, rows, servers, lfm):
    by_tag = defaultdict(list)
    for row in rows:
        by_tag[row["tag"]].append(row)
    if lfm:
        vocabulary = [range(128000)]
        for head in HEADS[1:]:
            path = LFM_ARTIFACTS / "vocabularies" / f"{head}.i32"
            vocabulary.append(set(np.fromfile(path, dtype="<i4").tolist()))
    else:
        vocabulary = vocabulary_ids(QWEN_ARTIFACTS)
    audited = Counter()
    with ZipFile(folder / "rounds.zip") as archive:
        assert archive.testzip() is None
        for server in servers:
            batch = by_tag[server["tag"]]
            mode = batch[0]["mode"]
            assert server["tps"] == tps(batch)
            assert server["draft_n"] == sum(r["timings"].get("draft_n", 0) for r in batch)
            assert server["accepted"] == sum(r["timings"].get("draft_n_accepted", 0) for r in batch)
            if mode not in HEADS + ROUTED:
                continue
            data = archive.read(server["tag"] + ".events")
            all_rows = [server["warm"], *batch]
            if lfm:
                check_lfm_events(data, all_rows, vocabulary)
            else:
                events = np.frombuffer(data, dtype=EVENT)
                check_trace(events, mode, all_rows, vocabulary)
                for rid, r in enumerate(batch, 1):
                    assert events["chosen"][events["request"] == rid].tolist() == r["heads"]
            audited[mode] += sum(len(r["heads"]) for r in batch)
    return dict(audited)


def sensitivity(rows, ids, fixed):
    """Drop all blocks with any series retry, both passes together, only for this check."""
    retry = {r["tag"]: r["block"] for r in rows if not r["tag"].endswith("-a0")}
    if not retry:
        return None
    blocked = sorted(set(retry.values()))
    kept = [r for r in rows if r["id"] in ids and r["block"] not in blocked]
    blocks = {r["block"] for r in kept}
    assert len(blocks) > 1
    draws = resample(len(blocks))
    round_rows = [r for r in kept if r["mode"] == "round"]
    effects = {k: paired(round_rows, [r for r in kept if r["mode"] == k], draws)
               for k in (fixed, "once", "python", "dflash2-4") if any(r["mode"] == k for r in kept)}
    return dict(retried=sorted(retry), omitted_blocks=blocked, remaining_blocks=len(blocks),
                tasks=len({r["id"] for r in kept}), contrasts=effects)


def agreement(rows, ids, fixed):
    """Group each divergent continuation and retain whole tasks for a post-hoc check."""
    groups = defaultdict(dict)
    for r in rows:
        group = groups[r["rep"], r["id"]]
        assert r["mode"] not in group
        group[r["mode"]] = tuple(r["tokens"]), r["stop"]

    cases, control_differences, omitted = [], [], set()
    for (rep, task), group in sorted(groups.items()):
        ref, stop = group["ar"]
        if group["round"] != group[fixed]:
            control_differences.append(dict(id=task, rep=rep))
        variants = defaultdict(list)
        for mode, output in group.items():
            if output != group["ar"]:
                variants[output].append(mode)
        if not variants:
            continue
        if task in ids:
            omitted.add(task)
        case = dict(id=task, rep=rep, heldout=task in ids, ar_length=len(ref), ar_stop=stop, variants=[])
        for (tokens, reason), modes in variants.items():
            first = next((dict(position=i, ar_token=a, other_token=b)
                          for i, (a, b) in enumerate(zip_longest(ref, tokens), 1) if a != b), None)
            case["variants"].append(dict(modes=sorted(modes), length=len(tokens), stop=reason, first=first))
        cases.append(case)

    # Never filter the primary estimate. This secondary sample is selected on observed output.
    kept = ids - omitted
    matched = [r for r in rows if r["id"] in kept and r["mode"] in ("round", fixed)]
    blocks = len({r["block"] for r in matched})
    effect = None
    if omitted and blocks > 1:
        effect = paired([r for r in matched if r["mode"] == "round"],
                        [r for r in matched if r["mode"] == fixed], resample(blocks))
    return dict(cases=cases, control=fixed, round_vs_control_differences=control_differences,
                heldout_all_agree=dict(omitted=sorted(omitted), tasks=len(kept), blocks=blocks, contrast=effect))


def audit(folder):
    state, summary = verify(folder)
    check_assets(state)
    lfm = state["primary"] == "full"
    panel = read(folder / "lfm-panel.json") if lfm else index()
    ids = {p["id"] for p in panel if in_panel(p["history"], "heldout")}
    servers = records(folder / "servers.jsonl.gz")
    rows = records(folder / "responses.jsonl.gz")
    rounds = audit_events(folder, rows, servers, lfm)
    for mode, count in rounds.items():
        assert count == summary["all"]["methods"][mode]["rounds"]
    first = {(r["id"], r["mode"]): r for r in rows if r["rep"] == 0}
    differences = []
    for r in rows:
        if r["rep"] == 1:
            ref = first[r["id"], r["mode"]]
            tokens, stop = r["tokens"] != ref["tokens"], r["stop"] != ref["stop"]
            if tokens or stop:
                differences.append(dict(id=r["id"], mode=r["mode"], tokens=tokens, stop=stop))
    alignment = agreement(rows, ids, state["primary"])
    mismatches = sum(m["mismatched_pairs"] for m in summary["all"]["methods"].values())
    assert sum(len(v["modes"]) for c in alignment["cases"] for v in c["variants"]) == mismatches
    return dict(run=state["run"], manifest_sha256=sha(folder / "sha256.json"),
                series=len(servers), checked_rounds=rounds, across_pass_differences=differences,
                paired_ar_checks=sum(r["mode"] != "ar" for r in rows),
                mismatched_pairs=mismatches, agreement=alignment,
                excluding_retried_blocks=sensitivity(rows, ids, state["primary"]))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    args = parser.parse_args()
    if not __debug__:
        parser.error("Verification requires assertions")
    print(json.dumps(audit(args.folder), indent=2, allow_nan=False))
