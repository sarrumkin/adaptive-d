"""Fixed-anchor analysis of recorded K3 proposals. Run without model weights."""
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path

from scheduler import allocations, priorities

SOURCE = Path(__file__).resolve().parents[2] / "data/b46a81f4-e11d-4c43-ba67-a4771884df32"
N = 8


def compare(batches):
    hits, sizes = Counter(), defaultdict(Counter)
    for batch in batches:
        curves = [priorities(r["confidence"]) for r in batch]
        minimum = [priorities(r["confidence"], min) for r in batch]
        slots = {"uniform": [2] * N, "full": [3] * N}
        for name, scores in (("survival", curves), ("minimum", minimum)):
            _, q, _ = next(allocations(scores, [3 * N]))
            slots[name] = [v - 1 for v in q]
        hits["oracle"] += min(2 * N, sum(r["matched"] for r in batch))
        for mode, lengths in slots.items():
            assert sum(lengths) == (3 if mode == "full" else 2) * N
            hits[mode] += sum(min(r["matched"], k) for r, k in zip(batch, lengths))
            sizes[mode].update(k + 1 for k in lengths)
    anchors = N * len(batches)
    return dict(batches=len(batches), anchors=anchors, matched=hits, query_lengths=sizes,
                progress_ratio=(anchors + hits["survival"]) / (anchors + hits["uniform"]),
                kept_fraction=hits["survival"] / hits["full"],
                time_ratio_to_full_for_parity=(anchors + hits["survival"]) / (anchors + hits["full"]))


def replay():
    raw = (SOURCE / "training-windows.jsonl").read_bytes()
    sha = hashlib.sha256(raw).hexdigest()
    assert sha == json.loads((SOURCE / "summary.json").read_text())["windows_sha256"]
    rows = [json.loads(s) for s in raw.splitlines()]
    assert len(rows) == 8439
    groups = defaultdict(lambda: defaultdict(dict))
    totals = Counter()
    for r in rows:
        a, b = r["proposed_ids"], r["expected_ids"]
        assert 1 <= len(a) == len(b) == len(r["confidence"]) <= r["k"] == 3
        assert next((i for i in range(len(a)) if a[i] != b[i]), len(a)) == r["matched"]
        assert r["previous_ids"] == [r["anchor_id"]] + a[:-1]
        g = r["group"]
        totals[g] += 1
        windows = groups[g][r["line"]]
        assert r["start"] not in windows
        if len(a) == 3:
            windows[r["start"]] = r

    out = dict(source_sha256=sha, groups={})
    for name, sources in groups.items():
        lines = sorted(sources)
        assert len(lines) == {"gazeta": 96, "broad": 8}[name]
        blocks, all_batches = [], []
        for i in range(0, len(lines), N):
            keys = lines[i:i+N]
            common = sorted(set.intersection(*(set(sources[k]) for k in keys)))
            batches = [[sources[k][t] for k in keys] for t in common]
            blocks.append(dict(lines=keys, **compare(batches)))
            all_batches.extend(batches)
        out["groups"][name] = dict(input_windows=totals[name], blocks=blocks, pooled=compare(all_batches))
    return out


if __name__ == "__main__":
    print(json.dumps(replay(), indent=2))
