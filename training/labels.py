"""Label all five proposals on the trajectory actually verified with Full."""
from collections import defaultdict
import gzip

import numpy as np

from evaluation.design import sha
from evaluation.traces import HEADS, INPUT, K, read_trace


def bounds(proposal, continuation):
    """A truncated matching prefix is a lower bound, never a rejection."""
    matched = 0
    for candidate, token in zip(proposal, continuation):
        if candidate != token:
            return matched, matched
        matched += 1
    return matched, K


def examples(out, split, rows):
    groups = defaultdict(list)
    for r in rows:
        assert r["mode"] == "teacher" and r["split"] == split
        groups[r["tag"]].append(r)

    xs, ys, locations, hashes = [], [], [], {}
    table = ["block\tposition\tid\tanchor_index\t" + "\t".join(HEADS) + "\tincluded"]
    for tag, batch in groups.items():
        events, states = read_trace(out / (tag + ".events"), True)
        hashes[tag + ".f32"] = sha(out / (tag + ".f32"))
        keep = []
        for j in np.flatnonzero(events["request"] > 0):
            e = events[j]
            r = batch[e["request"] - 1]
            i = int(e["pos"]) - r["timings"]["prompt_n"]
            assert r["tokens"][i] == e["anchor"] and r["position"] == e["request"] - 1
            suffix = r["tokens"][i+1:i+K+1]
            lengths = [bounds(proposal, suffix) for proposal in e["ids"]]
            include = lengths[0][0] == lengths[0][1]
            text = [f"{lo}:{hi}" for lo, hi in lengths]
            table.append("\t".join(map(str, (r["block"], r["position"], r["id"], i, *text, int(include)))))
            if include:
                keep.append(j)
                ys.append(lengths)
                locations.append((r["block"], r["position"], i))
        # Never pass the fourth draft state (used only to audit projections) to training.
        xs.append(states[keep, :INPUT])
    x, y = np.concatenate(xs), np.asarray(ys, dtype=np.int8)
    assert x.shape == (len(y), INPUT) and np.isfinite(x).all()
    assert y.shape == (len(x), len(HEADS), 2)
    dest = out / (split + ".npz")
    np.savez(dest, x=x, y=y, locations=np.array(locations, dtype="<i4"))
    raw = ("\n".join(table) + "\n").encode()
    (out / f"{split}-labels.tsv.gz").write_bytes(gzip.compress(raw, mtime=0))
    n = len(table) - 1
    result = dict(requests=len(rows), rounds=n, used=len(y), censored_stock=n-len(y),
                  input_dimension=INPUT, mean_bounds=y.mean(0).tolist(),
                  censored_heads=(y[:, :, 0] != y[:, :, 1]).sum(0).tolist(),
                  raw_state_sha256=hashes, matrix_sha256=sha(dest))
    print(split, "matched prefixes", len(y), "/", n, "mean accepted bounds", result["mean_bounds"])
    return result
