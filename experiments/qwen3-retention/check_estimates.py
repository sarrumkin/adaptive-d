"""Recompute paired effects from ORX records without importing the experiment code."""
import argparse
import gzip
import json
from math import fsum, isclose
from pathlib import Path
from statistics import quantiles

import numpy as np

HERE = Path(__file__).resolve().parent


def read(path):
    return json.loads(path.read_bytes())


def check(split, summary, locked):
    """Expand sampled block IDs and sum tokens and seconds over whole paired passes."""
    data = summary[split]
    methods = data["methods"]
    expected = locked[split]["modes"]
    assert set(methods) == set(expected)
    path = HERE / "data" / split
    assert read(path / "stage.json")["modes"] == expected
    samples = {m: {} for m in expected}
    with gzip.open(path / "responses.jsonl.gz", "rt") as f:
        for line in f:
            row = json.loads(line)
            key = row["block"], row["position"], row["rep"], row["id"]
            group = samples[row["mode"]]
            assert key not in group and row["split"] == split
            group[key] = row
    reference = samples["ar"]
    width = 10 if split == "test" else 1
    slots = {(b, i, p) for b in range(12) for i in range(width) for p in (0, 1)}
    assert len(reference) == len(slots) and {key[:3] for key in reference} == slots
    assert all(group.keys() == reference.keys() for group in samples.values())

    # Draw exactly the published bootstrap samples. Convert multiplicities back
    # to explicit blocks so no per-request or per-pass rate can be averaged.
    counts = np.random.default_rng(20261228).multinomial(12, [1 / 12] * 12, size=50_000)
    blocks = np.repeat(np.tile(np.arange(12), 50_000), counts.ravel()).reshape(-1, 12)
    rates = {}
    for mode, group in samples.items():
        stats = methods[mode]
        assert len(group) == stats["responses"]
        ids = {k for k in group if group[k]["tokens"] != reference[k]["tokens"]}
        stops = {k for k in group if group[k]["stop"] != reference[k]["stop"]}
        assert len(ids) == stats["mismatched_ids"] and len(stops) == stats["mismatched_stops"]
        assert len(ids | stops) == stats["mismatched_pairs"]
        wall = fsum(r["wall_s"] for r in group.values())
        assert isclose(wall / len(group), stats["mean_response_s"], rel_tol=1e-12)

        totals = []
        for b in range(12):
            rows = [r for (block, *_), r in group.items() if block == b]
            assert len(rows) == 2 * width
            ids = sum(len(r["tokens"][1:]) for r in rows)
            seconds = fsum(r["timings"]["predicted_ms"] / 1000 for r in rows)
            totals.append((ids, seconds))
        tokens, seconds = np.asarray(totals).T
        assert tokens.sum() == stats["counted_tokens"]
        assert isclose(seconds.sum(), stats["decode_s"], rel_tol=1e-12)
        pooled = tokens.sum() / seconds.sum()
        assert isclose(pooled, stats["tps"], rel_tol=1e-12)
        sampled = tokens[blocks].sum(axis=1) / seconds[blocks].sum(axis=1)
        rates[mode] = (pooled, sampled, tokens / seconds)

    primary = ("round", locked["selected"]["fixed"] if split == "test" else "once")
    pairs = set()
    for contrast in data["contrasts"]:
        a, b = contrast["candidate"], contrast["reference"]
        assert (a, b) not in pairs
        pairs.add((a, b))
        first, second = rates[a], rates[b]
        effect = 100 * (first[0] / second[0] - 1)
        assert abs(contrast["delta_pct"] - effect) < 1e-8
        assert sum(first[2] > second[2]) == contrast["wins"]
        effects = (100 * (first[1] / second[1] - 1)).tolist()
        cuts = quantiles(effects, n=40, method="inclusive")
        assert abs(cuts[0] - contrast["ci95_pct"][0]) < 1e-8
        assert abs(cuts[-1] - contrast["ci95_pct"][1]) < 1e-8
        if (a, b) == primary:
            print(f"{split} {a} vs {b} {effect:+.5f}% [{cuts[0]:+.5f}, {cuts[-1]:+.5f}]")
    assert primary in pairs
    print(f"{split} checked {len(samples)} methods and {len(pairs)} comparisons")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--summary", type=Path, default=HERE / "summary.json")
    args = parser.parse_args()
    if not __debug__:
        raise RuntimeError("Run without -O to enable all consistency checks")
    summary = read(args.summary)
    locked = read(HERE / "locked.json")
    assert summary["seed"] == 20261228 and summary["resamples"] == 50_000
    assert summary["selected"] == locked["selected"] and summary["policy"] == locked["policy"]
    check("test", summary, locked)
    if "mixed" in summary:
        check("mixed", summary, locked)
