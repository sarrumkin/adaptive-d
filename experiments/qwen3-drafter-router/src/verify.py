"""Independent CPU reconstruction of the compact DSpark heads on development states."""
import numpy as np
from gguf import GGUFReader

from engine import TARGET, DRAFT
from traces import HEADS, read_trace


def unpack(data):
    """Q8_0 row blocks contain one fp16 scale and 32 signed bytes."""
    a = np.ascontiguousarray(data).reshape(len(data), -1, 34)
    scale = np.ascontiguousarray(a[:, :, :2]).view("<f2").astype(np.float32)
    return (scale * a[:, :, 2:].view(np.int8)).reshape(len(data), -1)


def tensor(reader, name):
    t = next(t for t in reader.tensors if t.name == name)
    assert t.tensor_type.name == "Q8_0"
    return t.data


def verify(work, out, rows):
    def trace(name, states=False):
        return read_trace(out / f"p0-b00-{name}-a0.events", states)
    stock = trace("dspark-4")
    full = trace("fixed-151936")
    teacher, features = trace("teacher", True)
    for other in (full, teacher):
        for key in ("request", "pos", "anchor"):
            np.testing.assert_array_equal(stock[key], other[key])
        np.testing.assert_array_equal(stock["ids"][:, 2], other["ids"][:, 2])
    reference = {r["id"]: r for r in rows if r["mode"] == "dspark-4"}
    for r in rows:
        if r["mode"] in ("teacher", "fixed-151936"):
            assert all(r[k] == reference[r["id"]][k] for k in ("tokens", "stop"))
    shortlist = np.fromfile(work / "inputs/shortlist.i32", "<i4")
    target = GGUFReader(str(work / "models" / TARGET))
    draft = GGUFReader(str(work / "models" / DRAFT["dspark"]))
    output = tensor(target, "token_embd.weight")
    w1 = tensor(draft, "markov_w1.weight")
    w2 = tensor(draft, "markov_w2.weight")
    sample = np.linspace(np.flatnonzero(teacher["request"] > 0)[0], len(teacher)-1, 12, dtype=int)
    results = dict(nonwarm_rounds=int((teacher["request"] > 0).sum()),
                   all_rounds=len(teacher), full_proposal_mismatches=0,
                   sampled_rows=sample.tolist(), cpu_checks=[])
    for h, width in enumerate(HEADS[:2]):
        ids = shortlist[:width]
        proj, bias = unpack(output[ids]), unpack(w2[ids])
        for i in sample:
            token = int(teacher["anchor"][i])
            base = features[i].reshape(4, -1) @ proj.T
            predicted, margins = [], []
            for slot in range(4):
                logits = base[slot] + bias @ unpack(w1[token:token+1])[0]
                token = int(ids[logits.argmax()])
                predicted.append(token)
                margins.append(float(logits.max() - np.partition(logits, -2)[-2]))
            gpu = teacher["ids"][i, h].tolist()
            results["cpu_checks"].append(dict(width=width, index=int(i), cpu=predicted,
                                                metal=gpu, cpu_margins=margins))
    delta = sum(a != b for row in results["cpu_checks"] for a, b in zip(row["cpu"], row["metal"]))
    results.update(cpu_mismatches=delta, cpu_ids=4*len(results["cpu_checks"]))
    print("full vs stock exact proposal rounds", len(full), "CPU compact differences",
          delta, "/", results["cpu_ids"])
    return results
