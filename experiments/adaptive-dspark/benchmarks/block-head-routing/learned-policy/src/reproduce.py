"""Rebuild the study from the Git evidence alone. Use --full for every cached hidden state."""
import argparse
import gzip
import hashlib
import json
from pathlib import Path
import tarfile

import numpy as np

from common import read, sha
from controls import HEADS, check_trace, load, native_acceptance, schedule, summarize
from evaluate import summarize as aggregate
from events import audit_native, intervals
from features import supports
from freeze import freeze
from inspection import audit
from policy import calibrated_policy, choose, expected, model_features, predict
from router import Router
from samples import LAYERS, Sample, forward

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[4]
DATA = HERE/"data"


def same(a, b, where=""):
    if isinstance(a, dict):
        assert a.keys() == b.keys(), where
        for key in a:
            same(a[key], b[key], f"{where}/{key}")
    elif isinstance(a, (list, tuple)):
        assert len(a) == len(b), where
        for i, (x, y) in enumerate(zip(a, b, strict=True)):
            same(x, y, f"{where}/{i}")
    elif isinstance(a, float):
        assert np.isclose(a, b, rtol=2e-10, atol=1e-10), (where, a, b)
    else:
        assert a == b, (where, a, b)


def check_queues():
    """Reconstruct the committed input digest even without the original parquet shard."""
    manifest = read(HERE/"queues.json")
    prep = HERE.parents[2]/"dynaspec/data/prepare"
    ids = set()
    for split, expected_count in manifest["counts"].items():
        if split == "diagnostic":
            rows = [dict(r, block=0, cap=64, panel="pilot") for r in load(prep/"cal.jsonl")[:16]]
        else:
            rows = load(DATA/"teacher"/(split+"-prompts.jsonl.gz"))
            paired = load(DATA/"teacher"/("direct_"+split+"-prompts.jsonl.gz"))
            assert paired == [r for r in rows if r["panel"] != "chat"]
            if split == "train":
                rows = [dict(r, block=0, cap=64, panel="chat") for r in load(prep/"train.jsonl")]+rows
        assert len(rows) == expected_count
        count = 0
        for spec in (s for s in manifest["blocks"] if s["split"] == split):
            block = {k: spec[k] for k in ("panel", "block", "cap")}
            items = rows[count:count+spec["count"]]
            assert all(all(r[k] == v for k, v in block.items()) for r in items)
            for item in items:
                assert item["id"] not in ids
                ids.add(item["id"])
            values = [dict(id=r["id"], prompt=r["prompt"]) for r in items]
            encoded = json.dumps(dict(split=split, **block, items=values), sort_keys=True,
                                 separators=(",", ":"), ensure_ascii=False).encode()
            assert hashlib.sha256(encoded).hexdigest() == spec["sha256"]
            count += len(items)
        assert count == len(rows)
    print("Verified", len(ids), "unique input IDs and all queues against queues.json.")


def replay_calibration():
    directory = DATA/"calibration"
    records = load(directory/"responses.jsonl.gz")
    with tarfile.open(directory/"native.tar.gz") as archive:
        for block, slot, mode in schedule():
            text = archive.extractfile(f"b{block}-{slot}-{mode}.log").read().decode(errors="replace")
            raw = native_acceptance(text)[1:]
            subset = [r for r in records if r["block"] == block and r["mode"] == mode]
            assert all(r["slot"] == slot for r in subset)
            for log, r in zip(raw, subset, strict=True):
                assert log == r["native_cycles"] and check_trace(r, log) == r["valid_trace"]
    index = {x["id"]: x for x in load(DATA/"teacher/cal.jsonl.gz")}
    result = summarize(records)
    result["teacher_stock_diffs"] = [r["id"] for r in records if r["mode"] == "stock"
        and any(r[k] != index[r["id"]][k] for k in ("tokens", "native_stop"))]
    assert not result["teacher_stock_diffs"]
    assert all(r["prompt_ids"] == index[r["id"]]["rendered_ids"] and
               r["tokens"] == index[r["id"]]["tokens"] and
               r["native_stop"] == index[r["id"]]["native_stop"]
               for r in records if r["mode"] != "ar")
    with gzip.open(directory/"responses.jsonl.gz") as f:
        result["responses_sha256"] = hashlib.file_digest(f, "sha256").hexdigest()
    same(result, read(directory/"summary.json"))
    return result, records


def replay_labels(records, full=False):
    masks, _ = supports(ROOT)
    router = Router()
    np.testing.assert_array_equal(router.prefix.masks, masks)
    for key, evidence in read(DATA/"labels/summary.json").items():
        sample = Sample(DATA/"labels", key)
        a = sample.data
        if key == "archive":
            path = HERE.parents[2]/"dynaspec/data/teacher/teacher-requests.tar.gz"
            with tarfile.open(path) as archive:
                raw = archive.extractfile("train.jsonl").read()
        else:
            raw = gzip.decompress((DATA/"teacher"/(key+".jsonl.gz")).read_bytes())
            text = gzip.decompress((DATA/"teacher"/(key+"-prompts.jsonl.gz")).read_bytes())
            assert hashlib.sha256(text).hexdigest() == evidence["alignment"]["prompts_sha256"]
        assert hashlib.sha256(raw).hexdigest() == evidence["alignment"]["responses_sha256"]
        trace_info = read(DATA/"traces.json").get(key, {})
        if "prefix" in trace_info:
            original = trace_info["prefix"]
            section = b"".join(raw.splitlines(keepends=True)[:original["count"]])
            assert hashlib.sha256(section).hexdigest() == original["journal"]
            if full:
                end = json.loads(section.splitlines()[-1])["trace_end"]
                with (ROOT/trace_info["file"]).open("rb") as f:
                    length = 16+end*(2048+18)*4
                    h = hashlib.sha256()
                    while length:
                        block = f.read(min(length, 1 << 20))
                        assert block
                        h.update(block)
                        length -= len(block)
                assert h.hexdigest() == original["trace_prefix"]
        replies = [json.loads(line) for line in raw.splitlines()]
        assert [x["id"] for x in replies] == [x["id"] for x in sample.prompts]
        if key == "archive":
            prompts = load(HERE.parents[2]/"dynaspec/data/prepare/train.jsonl")
        else:
            prompts = [json.loads(line) for line in text.splitlines()]
        assert [x["id"] for x in replies] == [x["id"] for x in prompts]
        if key.startswith("direct_"):
            orig = key.removeprefix("direct_")+".jsonl.gz"
            lookup = {r["id"]: r["rendered_ids"] for r in load(DATA/"teacher"/orig)}
            assert all(r["rendered_ids"] == lookup[r["id"]]+[124902, 8] for r in replies)
        for i, (g, p, off) in enumerate(zip(a["group"], a["position"], a["offset"], strict=True)):
            reply = replies[g]
            assert reply["trace_start"] <= off < reply["trace_end"] and off % 4 == 0
            assert len(reply["tokens"]) >= p+6
            assert a["truth"][i].tolist() == reply["tokens"][p+1:p+5]
            if i and g == a["group"][i-1]:
                assert p == a["position"][i-1]+1+a["y"][i-1, 0, 0]
                assert off == a["offset"][i-1]+4
            else:
                assert p == 0 and off == reply["trace_start"]
                if full:
                    router.begin(reply["rendered_ids"])
            if full:
                lex, phase = router.prefix.build(router.request, reply["tokens"][:p+1])
                np.testing.assert_array_equal(lex, a["lex"][i])
                assert phase == a["phase"][i]
        assert np.array_equal(intervals(a["top"], a["truth"], masks), a["y"])
        if key == "cal":
            same(audit_native(replies, records, a), read(DATA/"labels/audit-native.json"))
        if full:
            trace = sample.trace(ROOT)
            assert np.array_equal(trace["top"][a["offset"][:, None]+np.arange(4)], a["top"])
            assert np.array_equal(trace["prev"].reshape(-1, 4)[:, 1:],
                                  trace["top"][:, 0].reshape(-1, 4)[:, :-1])
            assert np.array_equal(trace["pos"].reshape(-1, 4),
                                  np.tile(np.arange(4), (len(trace)//4, 1)))
    print("Rebuilt the K4 intervals, paired input IDs and native calibration audit.")


def replay_weights(decision, full=False):
    checks = {}
    router = Router()
    for key in ("cal", "direct_cal", "test", "direct_test"):
        sample = Sample(DATA/"labels", key)
        with np.load(DATA/"labels"/(key+"-hidden.npz")) as stored:
            ids, hidden = stored["indices"], stored["hidden"]
        checks[key] = len(sample.y) if full else len(ids)
        inputs = load(DATA/"teacher"/(key+".jsonl.gz"))
        source = "models" if "cal" in key else "predictions"
        with np.load(DATA/source/router.name/(key+".npz")) as stored:
            for i, h in zip(ids, hidden, strict=True):
                row = inputs[sample.group[i]]
                router.begin(row["rendered_ids"])
                prefix = row["tokens"][:sample.data["position"][i]+1]
                outcome = router.decide(prefix, lfm=h[0], shared=h[1:])
                assert outcome["head"] == HEADS[stored["choice"][i]]
                lex, phase = router.prefix.build(router.request, prefix)
                np.testing.assert_array_equal(lex, sample.data["lex"][i])
                assert phase == sample.data["phase"][i]
        for name, spec in decision["candidates"].items():
            model = spec["model"]
            folder = DATA/"models"/name
            assert sha(folder/"weights.npz") == model["weights_sha256"]
            with np.load(folder/"weights.npz") as file:
                weights = dict(file)
            if full:
                pred = forward([sample], ROOT, model, weights, lambda: None)
                take = slice(None)
            else:
                f = model["features"]
                take = ids
                x = sample.data["lex"][ids]
                if f == "pilot":
                    x = x[:, :7]
                if f == "confidence":
                    x = np.column_stack((x, sample.data["confidence"][ids]))
                raw = np.column_stack((x, hidden[:, list(LAYERS[f])].reshape(len(ids), -1)))
                pred = predict(model_features(raw, weights, model["architecture"]), weights, model["architecture"])
            where = folder if "cal" in key else DATA/"predictions"/name
            with np.load(where/(key+".npz")) as stored:
                np.testing.assert_allclose(pred, stored["logits"][take], rtol=5e-5, atol=5e-5)
                mu = expected(pred, model["objective"])
                np.testing.assert_array_equal(choose(mu, model["policy"]), stored["choice"][take])
                if key == "cal" and name != "pilot":
                    curve = read(folder/"curve.json")
                    assert [row["epoch"] for row in curve] == model["checkpoints"]
                    best = max(curve, key=lambda row: row["metrics"]["public"]["ratio"])
                    assert best["epoch"] == model["epoch"]
                    same(best["metrics"], read(folder/"summary.json")["cal"])
                    all_mu = expected(stored["logits"], model["objective"])
                    locked = calibrated_policy(all_mu, sample.panel == "public", np.array(decision["prices"]))
                    same(locked, model["policy"])
    print("Replayed weights for each model on these anchor counts", checks)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--full", action="store_true")
    args = parser.parse_args()
    runs = read(HERE/"runs.json")
    successful = {r["stage"]: r for r in runs if r["answered"]}
    assert len({r["run_id"] for r in runs}) == len(runs)
    assert successful["freeze"]["finished_msk"] < successful["held"]["created_msk"]
    assert successful["held"]["finished_msk"] <= successful["evaluation"]["created_msk"]
    assert successful["held"]["config"]["splits"] == ["test", "direct_test"]
    assert successful["evaluation"]["config"]["traces"] == {
        key: successful["held"]["run_id"] for key in ("test", "direct_test")}
    for run in runs:
        assert sha(HERE/run["log"]) == run["log_sha256"]
        assert sha(HERE/run["snapshot"]) == run["snapshot_sha256"]
        with tarfile.open(HERE/run["snapshot"]) as src:
            assert json.load(src.extractfile("stage.json")) == run["config"]
            if run["stage"] == "held":
                assert src.extractfile("locked-decision.json").read() == (HERE/"decision.json").read_bytes()
                assert src.extractfile("locked-methods.md").read() == (HERE/"methods.md").read_bytes()
        if run["answered"] and "decision" in run["config"]:
            assert run["config"]["decision"] == sha(HERE/"decision.json")
            assert run["config"]["selection"] == successful["freeze"]["run_id"]
        if run["answered"]:
            log = (HERE/run["log"]).read_text()
            meta = json.loads(log.splitlines()[0].removeprefix("LFM vocabulary K4 "))
            assert (meta["run"], meta["commit"], meta["stage"]) == (
                run["run_id"], run["commit"], run["config"])
            assert "FINAL " in log
            if run["stage"] == "evaluation":
                held = json.loads(log.split("FINAL holdout ")[-1].splitlines()[0])
                assert held["sha256"] == sha(HERE/"summary.json")
    check_queues()
    calibration, records = replay_calibration()
    replay_labels(records, args.full)
    decision = read(HERE/"decision.json")
    spec = next(r["config"] for r in runs if r["stage"] == "freeze" and r["answered"])
    for name, run_id in spec["models"].items():
        stage = successful[name]
        assert stage["run_id"] == run_id and stage["finished_msk"] <= successful["freeze"]["created_msk"]
        training = stage["config"]["training"]
        assert set(training) <= {"archive", "train", "direct_train"} and len(set(training)) == len(training)
        sizes = read(DATA/"labels/summary.json")
        model = decision["candidates"][name]["model"]
        assert model["training"] == training
        assert all(model[k] == v for k, v in stage["config"]["model"].items())
        assert model["train_examples"] == sum(sizes[k]["n"] for k in training)
    locked = freeze(DATA/"labels", calibration, spec["models"], lambda k: DATA/"models"/k)
    same(locked, decision)
    replay_weights(decision, args.full)
    pilot = read(HERE.parent/"lfm-pilot/summary.json")
    result = aggregate(DATA/"labels", DATA/"predictions", decision, calibration, pilot)
    same(result, read(HERE/"summary.json"))
    if "inspection" in successful:
        audit_file = HERE/"audit.json"
        stage = successful["inspection"]
        log = (HERE/stage["log"]).read_text()
        assert json.loads(log.split("FINAL audit ")[-1].splitlines()[0])["sha256"] == sha(audit_file)
        assert all(sha(HERE/k) == v for k, v in stage["config"]["inputs"].items())
        same(audit(HERE), read(audit_file))
    print("Matched all saved metrics. Winner", result["selected"])
    for key in ("test", "direct_test"):
        for panel, row in result[key].items():
            main = row["models"][result["selected"]]
            print(key, panel, "eligible", row["eligible"], "ratio", main["ratio"], "interval", main["ci"])


if __name__ == "__main__":
    main()
