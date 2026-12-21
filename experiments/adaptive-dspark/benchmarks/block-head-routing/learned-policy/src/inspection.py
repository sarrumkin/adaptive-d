"""Post-selection audit of support misses and actual fenced snippets on frozen decisions."""
import json

import numpy as np

from common import STUDY, emit, read, sha, write
from controls import HEADS, load
from metrics import attributions, crossing, progress
from samples import Sample


def losses(part, choices, masks, cost, indices):
    """Check that every loss relative to stock begins with a missing target ID."""
    y = part.y[indices]
    a = choices[indices]
    truth = part.data["truth"][indices]
    baseline = y[:, 0, 0].astype(int)
    chosen = progress(y, a)-1
    short = chosen[:, 0] < baseline
    i = np.flatnonzero(short)
    missing = truth[i, chosen[i, 0]]
    assert not masks[a[i], missing].any()
    assert (chosen[i, 0] == chosen[i, 1]).all()
    # While the full teacher is correct, retaining its argmax suffices.
    included = masks[a[:, None], truth]
    span = np.logical_and.accumulate(included, axis=1).sum(1)
    assert np.array_equal(np.minimum(span, baseline), np.minimum(chosen[:, 0], baseline))
    lost = baseline[i]-chosen[i, 0]
    return dict(n=len(a), shortened=len(i), missing_at_failure=len(missing),
                position_counts=np.bincount(chosen[i, 0], minlength=4).tolist(),
                lost_counts=np.bincount(lost, minlength=5)[1:].tolist(),
                lost=int(lost.sum()), stock_id_gain=int(np.sum(baseline-chosen[:, 0])),
                contributions=attributions(y, cost, a, 0))


def audit(study):
    data = study/"data"
    main = read(study/"summary.json")
    decision = read(study/"decision.json")
    name = decision["winner"]
    assert main["selected"] == name and main["public_fixed"] == HEADS[0]
    assert sha(data/"labels/lexicon.npz") == decision["lexicon_sha256"]
    with np.load(data/"labels/lexicon.npz") as f:
        masks = f["masks"]
    price = np.array(decision["prices"])
    result = dict(decision=sha(study/"decision.json"), summary=sha(study/"summary.json"))
    for key in ("test", "direct_test"):
        sample = Sample(data/"labels", key)
        replies = load(data/"teacher"/(key+".jsonl.gz"))
        assert [x["id"] for x in replies] == [x["id"] for x in sample.prompts]
        with np.load(data/"predictions"/name/(key+".npz")) as f:
            a = f["choice"]
        public = sample.panel == "public"
        summary = losses(sample, a, masks, price, public)
        assert summary["contributions"] == main[key]["public"]["attribution"]
        family = np.array([q["id"].split("/")[0] for q in sample.prompts])[sample.group]
        summary["family"] = {
            str(k): losses(sample, a, masks, price, public & (family == k))
            for k in np.unique(family[public])}
        responses = {}
        for panel in main[key]:
            rows = [r for r in replies if r["panel"] == panel]
            responses[panel] = dict(n=len(rows), at_cap=sum(r["native_stop"] == "limit" for r in rows),
                closes_think=sum(124902 in r["tokens"] for r in rows),
                generated_ids=sum(len(r["tokens"]) for r in rows))
        original = crossing(sample, a, price, 0)
        assert original == main[key]["mixed"]["crossing"]
        matched = {record["id"] for record in original["details"]}
        snippets = []
        for record, reply in zip(sample.prompts, replies, strict=True):
            if record["id"] not in matched:
                continue
            assert key == "direct_test"
            info, _, body = reply["text"].partition(chr(96)*3)[2].partition("\n")
            body = body.partition(chr(96)*3)[0]
            python = info.strip().lower() in {"python", "py", "python3"} and bool(body.strip())
            snippets.append(dict(id=record["id"], block=record["block"], language=info,
                                first_line=body.splitlines()[0], python=python))
            record["has_transition"] = python
        restricted = crossing(sample, a, price, 0)
        assert restricted["matched"] == sum(s["python"] for s in snippets)
        result[key] = dict(public=summary, responses=responses, first_fences=snippets,
                           python_only=restricted)
    return result


def run(root, out, cfg):
    study = root/STUDY
    for filename, digest in cfg["inputs"].items():
        assert sha(study/filename) == digest
    result = audit(study)
    write(out/"audit.json", result)
    plain = result["test"]["public"]
    direct = result["direct_test"]["public"]
    sections = result["direct_test"]["python_only"]
    emit("audit", 2, 2, "formats", missed=plain["shortened"], python=sections["matched"])
    print("FINAL audit", json.dumps(dict(
        public={k: plain[k] for k in ("shortened", "missing_at_failure", "lost")},
        closed={k: direct[k] for k in ("shortened", "missing_at_failure", "lost")},
        fences=sections["matched"], ratio_vs_keep=sections.get("ratio_vs_keep"),
        sha256=sha(out/"audit.json"))))
