"""Rank configurations and measure prices without opening any held-out answers."""
from collections import defaultdict

from evidence import totals, tps
from traces import HEADS


def candidates():
    grid = ["ar"]
    for method, limit in (("dspark", 8), ("dflash2", 7), ("eagle3", 7)):
        grid.extend(f"{method}-{k}" for k in range(1, limit + 1))
    grid.extend(f"fixed-{width}" for width in HEADS)
    return grid


def select(rows):
    by_mode = defaultdict(list)
    for r in rows:
        by_mode[r["mode"]].append(r)
    assert set(by_mode) == set(candidates())
    ar = {r["id"]: r for r in by_mode["ar"]}
    assert len(ar) == 60
    scores, winners = {}, {}
    for mode in candidates():
        group = by_mode[mode]
        assert [r["id"] for r in group] == list(ar) and len(group) == 60
        n, seconds = totals(group)
        timing = [r["timings"] for r in group]
        rounds = sum(t.get("draft_rounds", 0) for t in timing)
        score = dict(tps=tps(group), responses=len(group), steps=n, decode_s=seconds,
                     proposed=sum(t.get("draft_n", 0) for t in timing),
                     accepted=sum(t.get("draft_n_accepted", 0) for t in timing),
                     maximum=max(t.get("draft_max_actual", 0) for t in timing),
                     rounds=rounds, ms_per_round=1000 * seconds / rounds if rounds else None,
                     token_mismatch=sum(r["tokens"] != ar[r["id"]]["tokens"] for r in group),
                     stop_mismatch=sum(r["stop"] != ar[r["id"]]["stop"] for r in group))
        scores[mode] = score
        if mode == "ar":
            continue
        method, k = mode.split("-")
        assert score["maximum"] == (4 if method == "fixed" else int(k))
        assert 0 < score["accepted"] < score["proposed"]
        if method not in winners or score["tps"] > scores[winners[method]]["tps"]:
            winners[method] = mode
    costs = [scores[f"fixed-{h}"]["ms_per_round"] / 1000 for h in HEADS]
    return dict(scores=scores, selected=winners, cost_s=costs,
                test_modes=["ar", *winners.values(), "adaptive"])
