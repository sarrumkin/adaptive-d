"""Paired block estimates on the full panels, including divergent generations."""
from collections import defaultdict

import numpy as np

from .design import BLOCKS, modes, schedule, size
from .engine import tps

SEED, RESAMPLES = 20261228, 50_000


def key(row):
    return row["rep"], row["block"], row["position"], row["id"]


def check_design(rows, split, selected):
    """Require the planned order, one slot and the same inputs on both passes."""
    if split not in ("test", "mixed"):
        raise ValueError(f"No primary estimate for {split}")
    planned = modes(split, selected)
    expected = [(s, rep, block, mode, i) for s, rep, block, mode in schedule(split, planned)
                for i in range(size(split))]
    actual = [(r["split"], r["rep"], r["block"], r["mode"], r["position"]) for r in rows]
    if actual != expected:
        raise ValueError("Incomplete panel or wrong order of requests or methods")
    inputs = {}
    for r in rows:
        identity = r["id"], r["family"], r["timings"]["prompt_n"]
        if inputs.setdefault((r["block"], r["position"]), identity) != identity:
            raise ValueError("An input differs between paired measurements")
        if (r["slot"] != 0 or r["timings"]["cache_n"] != 0 or
                len(r["tokens"]) != r["timings"]["predicted_n"] or not r["tokens"]):
            raise ValueError("Inconsistent token counts, slot or cache")
    if len({v[0] for v in inputs.values()}) != BLOCKS[split] * size(split):
        raise ValueError("Duplicated requests")


def totals(rows):
    return (sum(len(r["tokens"]) - 1 for r in rows),
            sum(r["timings"]["predicted_ms"] for r in rows) / 1000)


def resample(n):
    """The columns are block multiplicities. Each draw is shared by every method."""
    return np.random.default_rng(SEED).multinomial(n, np.full(n, 1 / n), size=RESAMPLES)


def paired(left, right, draws):
    if sorted(map(key, left)) != sorted(map(key, right)):
        raise ValueError("Paired comparisons require identical request and pass IDs")
    blocks = sorted({r["block"] for r in left})
    if draws.shape[1] != len(blocks):
        raise ValueError("Bootstrap must sample whole blocks")
    sums = np.asarray([
        [*totals([r for r in left if r["block"] == b]), *totals([r for r in right if r["block"] == b])]
        for b in blocks])
    a, b, c, d = (draws @ sums).T
    effects = 100 * (a*d / (b*c) - 1)
    point = 100 * (tps(left)/tps(right) - 1)
    rates = sums[:, 0] / sums[:, 1] / (sums[:, 2] / sums[:, 3])
    passes = []
    for rep in sorted({r["rep"] for r in left}):
        rate = tps([r for r in left if r["rep"] == rep]) / tps([r for r in right if r["rep"] == rep])
        passes.append(100 * (rate - 1))
    return dict(candidate=left[0]["mode"], reference=right[0]["mode"], delta_pct=point,
                ci95_pct=np.quantile(effects, [.025, .975]).tolist(), by_pass_pct=passes,
                blocks=len(blocks), wins=int((rates > 1).sum()), by_block_pct=((rates - 1) * 100).tolist())


def draft_counts(rows):
    timing = [r["timings"] for r in rows]
    return tuple(sum(t.get(key, 0) for t in timing)
                 for key in ("draft_rounds", "draft_n", "draft_n_accepted"))


def summarize_method(rows, ar):
    counted, seconds = totals(rows)
    reference = {key(r): r for r in ar}
    diffs = []
    for row in rows:
        base = reference[key(row)]
        ids = row["tokens"] != base["tokens"]
        stop = row["stop"] != base["stop"]
        if ids or stop:
            diffs.append(dict(id=row["id"], rep=row["rep"], tokens=ids, stop=stop))
    wall = np.array([r["wall_s"] for r in rows])
    rounds, proposed, accepted = draft_counts(rows)
    # n-gram falls back to single-token decoding on misses. Its draft_rounds
    # excludes those steps while counted_tokens still includes their tokens.
    continuous = rounds and not rows[0]["mode"].startswith("ngram-")
    return dict(responses=len(rows), counted_tokens=counted, decode_s=seconds, tps=counted / seconds,
                versus_ar=tps(rows)/tps(ar), mean_response_s=float(wall.mean()),
                p95_response_s=float(np.quantile(wall, .95)), completion_s=float(wall.sum()),
                tps_by_pass=[tps([r for r in rows if r["rep"] == rep]) for rep in (0, 1)],
                rounds=rounds, proposed=proposed, accepted=accepted,
                acceptance=accepted/proposed if proposed else None,
                tokens_per_round=counted/rounds if continuous else None,
                mismatched_ids=sum(d["tokens"] for d in diffs), mismatched_stops=sum(d["stop"] for d in diffs),
                mismatched_pairs=len(diffs), differences=diffs)


def analyze_panel(rows, split, selected):
    check_design(rows, split, selected)
    groups = defaultdict(list)
    for row in rows:
        groups[row["mode"]].append(row)
    summaries = {m: summarize_method(g, groups["ar"]) for m, g in groups.items()}
    draws = resample(BLOCKS[split])
    pairs = [("round", selected["fixed"]), ("round", "once"), ("round", "general"),
             ("specialists", selected["fixed8"]), ("round", "ar"), (selected["fixed"], "ar")]
    if split == "test":
        for ref in (selected["dspark"], selected["dflash2"], selected["eagle3"], selected["ngram"]):
            pairs.extend([("round", ref), (selected["fixed"], ref)])
        pairs.extend((m, "full") for m in ("fr32", "russian", "python", "spanish"))
    contrasts = [paired(groups[a], groups[b], draws) for a, b in pairs]
    families = {}
    for family in sorted({r["family"] for r in rows}):
        samples = {m: [r for r in group if r["family"] == family] for m, group in groups.items()}
        ar = tps(samples["ar"])
        families[family] = {}
        for mode, sample in samples.items():
            rate = tps(sample)
            rounds, proposed, accepted = draft_counts(sample)
            families[family][mode] = dict(tps=rate, versus_ar=rate/ar, rounds=rounds,
                                          proposed=proposed, accepted=accepted,
                                          accepted_per_round=accepted/rounds if rounds else None)
    return dict(methods=summaries, contrasts=contrasts, families=families)
