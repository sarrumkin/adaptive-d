"""Inspect the first mismatching token on a fresh diagnostic decode without timing claims."""
import argparse
import json
from itertools import groupby

from analyze import divergence, same
from evidence import DATA, ROOT, read, rows_for


def examples(splits=("cal", "test")):
    # Key by prompt, not by pass. One diagnostic decode can verify both original replicates.
    result = []
    for split in splits:
        rows = rows_for(split)
        refs = {(r["id"], r["rep"]): r for r in rows if r["mode"] == "ar"}
        cases = {r["id"] for r in rows if not same(r, refs[(r["id"], r["rep"])])}
        result.extend(dict(split=split, id=key) for key in sorted(cases))
    return result


def configuration(extended=False):
    cfg = read(DATA / "test/stage.json")
    splits = ("cal", "replication") if extended else ("cal", "test")
    cfg.update(stage="probe", top_n=3, cases=examples(splits),
               input_sha256={k: read(DATA / k / "stage.json")["input_sha256"] for k in splits})
    if extended:
        from fetch import sha
        cfg["replay_sha256"] = sha(DATA / "replay.json")
    return cfg


def top(row, pos):
    if pos is None or pos >= len(row["top"]) or row["top"][pos] is None:
        return None
    ranked = row["top"][pos]
    assert len(ranked) == 3 and all(a[1] >= b[1] for a, b in zip(ranked, ranked[1:]))
    return dict(token=row["tokens"][pos], candidates=ranked, gap=ranked[0][1] - ranked[1][1],
                is_top=row["tokens"][pos] == ranked[0][0])


def discrepancies(extended=False):
    key = "probe-extended" if extended else "probe"
    cfg = read(DATA / key / "stage.json")
    assert cfg == configuration(extended)
    rows = rows_for(key)
    for r in rows:
        assert len(r["top"]) == len(r["tokens"])
        assert r["probability_ids"] == [i for i, topk in zip(r["tokens"], r["top"]) if topk is not None]
    ids = [r["id"] for r in cfg["cases"]]
    modes = cfg["modes"]
    assert [(r["mode"], r["id"]) for r in rows] == [(m, i) for m in modes for i in ids]
    check = {(r["id"], r["mode"]): r for r in rows}
    pairs, n, matched, seen = [], 0, 0, set()
    for split in cfg["input_sha256"]:
        original = rows_for(split)
        reference = {(r["id"], r["rep"]): r for r in original if r["mode"] == "ar"}
        for r in original:
            ident, rep, mode = r["id"], r["rep"], r["mode"]
            if ident not in ids or mode not in modes:
                continue
            probe = check[ident, mode]
            n += 1
            matched += same(r, probe)
            base = reference[ident, rep]
            if same(r, base):
                continue
            greedy = check[ident, "ar"]
            pos = divergence(r, base)
            repeated = same(greedy, base) and same(probe, r)
            original_ids = (None if pos is None or pos >= min(len(base["tokens"]), len(r["tokens"]))
                            else [base["tokens"][pos], r["tokens"][pos]])
            a = top(greedy, pos) if repeated else None
            b = top(probe, pos) if repeated else None
            flip = bool(a and b and a["is_top"] and b["is_top"] and
                        [v[0] for v in a["candidates"][:2]] == [v[0] for v in b["candidates"][1::-1]])
            if repeated and a and b:
                seen.add((ident, pos))
            pairs.append(dict(split=split, id=ident, rep=rep, mode=mode, index=pos,
                              original_ids=original_ids, both_reproduced=repeated,
                              ar=a, draft=b, top_two_reversed=flip))
    return dict(distinct_prompts=len(ids), decodes=len(rows), reference_checks=n,
                matching_rechecks=matched, distinct_positions=len(seen),
                original_disagreements=len(pairs), reproduced=sum(p["both_reproduced"] for p in pairs),
                top_two_reversed=sum(p["top_two_reversed"] for p in pairs), pairs=pairs)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--extended", action="store_true")
    args = parser.parse_args()
    report = discrepancies(args.extended)
    path = ROOT / "analysis" / ("probe-extended.json" if args.extended else "probe.json")
    path.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print({k: v for k, v in report.items() if k != "pairs"})
    for key, group in groupby(sorted(report["pairs"], key=lambda r: r["id"]), key=lambda r: r["id"]):
        pairs = list(group)
        gaps = [p[which]["gap"] for p in pairs for which in ("ar", "draft") if p[which]]
        print(key, len(pairs), "mode/pass pairs", "logprob gaps", (min(gaps), max(gaps)) if gaps else None)
