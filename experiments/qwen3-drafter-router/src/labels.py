"""Create matched-prefix supervision, with the full draft driving generation."""
import gzip
import json
from pathlib import Path

import numpy as np

from fetch import sha
from traces import F, K, buckets, histogram, read_trace


def prefix_length(ids, continuation):
    """First rejection or K matches identify the outcome. A shorter match is censored."""
    for i, (proposal, actual) in enumerate(zip(ids, continuation)):
        if proposal != actual:
            return i
    return K if len(continuation) >= K else -1


def examples(work, out, rows):
    inputs = json.loads((work / "inputs/train.json").read_bytes())
    rank = buckets(np.fromfile(work / "inputs/shortlist.i32", "<i4"))
    assert [r["id"] for r in rows] == [r["id"] for r in inputs]
    xs, ys, groups, offsets = [], [], [], []
    table = ["block\tposition\tid\tanchor_index\tlength_4096\tlength_32768\tlength_full\tincluded"]
    raw_hashes = {}
    for block in range(24):
        batch = rows[10*block:10*(block+1)]
        attempt = batch[0]["attempt"]
        path = out / f"p0-b{block:02d}-teacher-a{attempt}.events"
        ev, hidden = read_trace(path, True)
        raw_hashes[path.stem + ".f32"] = sha(path.with_suffix(".f32"))
        for j in np.flatnonzero(ev["request"] > 0):
            e = ev[j]
            pos = int(e["request"]) - 1
            r = batch[pos]
            i = int(e["pos"]) - r["timings"]["prompt_n"]
            assert r["tokens"][i] == e["anchor"] and r["position"] == pos
            lengths = [prefix_length(seq, r["tokens"][i + 1:i + K + 1]) for seq in e["ids"]]
            include = min(lengths) >= 0
            table.append("\t".join(map(str, (block, pos, r["id"], i, *lengths, int(include)))))
            if not include:
                continue
            prefix = inputs[10*block + pos]["tokens"] + r["tokens"][:i + 1]
            assert len(prefix) == e["pos"] + 1
            xs.append(np.concatenate([hidden[j], histogram(prefix, rank)]))
            ys.append(lengths)
            groups.append(block)
            offsets.append([pos, i])
    x = np.stack(xs)
    y = np.asarray(ys, np.int8)
    del xs
    assert x.shape == (len(y), F) and np.isfinite(x).all()
    # Storage uses one signed byte per standardized activation. No test statistics enter the fit.
    mean = x.mean(axis=0, dtype=np.float64).astype("<f4")
    invsd = (1 / np.maximum(x.std(axis=0, dtype=np.float64), 1e-5)).astype("<f4")
    x -= mean
    x *= invsd
    np.clip(x, -6, 6, out=x)
    np.rint(x * 20, out=x)
    np.savez_compressed(out / "train.npz", features=x.astype(np.int8), y=y, mean=mean, invsd=invsd,
                        block=np.array(groups, np.int8), offsets=np.array(offsets, np.int16))
    (out / "labels.tsv.gz").write_bytes(gzip.compress(("\n".join(table) + "\n").encode(), mtime=0))
    n = len(table) - 1
    info = dict(requests=len(inputs), rounds=n, used=len(y), censored=n-len(y),
                input_dimension=F, avg_length=y.mean(0).tolist(),
                paired_difference_count=(y[:, :2] != y[:, 2:]).sum(0).tolist(),
                raw_state_sha256=raw_hashes, training_sha256=sha(out / "train.npz"))
    print("matched prefixes", info["used"], "/", n, "mean accepted", info["avg_length"])
    return info
