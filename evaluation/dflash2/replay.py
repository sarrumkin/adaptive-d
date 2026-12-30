"""Audit portable DFlash2 measurements and reconstruct the paired contrasts offline."""
import argparse
from collections import Counter, defaultdict
import gzip
import json
from pathlib import Path
import zipfile

import numpy as np

from evaluation.analyze import responses
from evaluation.comparisons import (RESAMPLES, SEED, draft_counts, key, paired,
                                    resample, summarize_method)
from evaluation.design import DEV, DSPARK_RESULTS, ROOT, protocol_sha256, read, save, sha
from evaluation.engine import tps
from evaluation.evidence import panel_index
from evaluation.humaneval import panel as human
from evaluation.quality import summarize
from evaluation.traces import EVENT, HEADS, ROUTED, check_trace, vocabulary_ids
from src import QWEN_ARTIFACTS
from training.labels import bounds
from .assets import expected_inputs, validate_locked
from .design import (DSPARK, OLD, PANELS, POLICY, PROTOCOL, STAGES, STOCK, methods,
                     requests, schedule, select, sources)
from .fit import oracle
from .verify import selection_errors

RESULTS = ROOT / "results/dflash2"


def check_matrix(rows, stage, selected):
    index = panel_index(DSPARK_RESULTS / "data")
    for item in human.index():
        index["humaneval", int(item["block"]), int(item["position"])] = (
            item["id"], "code", int(item["input_tokens"]))
    sizes = Counter((s, b) for s, b, _ in index)
    sizes["dev", 0] = len(DEV)
    expected = [(s, rep, block, mode, i) for s, rep, block, mode in schedule(stage, selected)
                for i in range(sizes[s, block])]
    actual = [(r["split"], r["rep"], r["block"], r["mode"], r["position"]) for r in rows]
    if actual != expected or len(rows) != requests(stage, selected):
        raise ValueError(f"{stage} has missing, duplicated or misordered observations")
    for r in rows:
        t = r["timings"]
        slot = r["split"], r["block"], r["position"]
        expected_input = index.get(slot, (f"dev/{slot[2]}", "dev", t["prompt_n"]))
        if (r["id"], r["family"], t["prompt_n"]) != expected_input:
            raise ValueError(f"Incorrect input at {slot}")
        cap = 512 if r["split"] == "mixed" else 128
        if (r["slot"] != 0 or t["cache_n"] or t["predicted_n"] != len(r["tokens"])
                or not 1 <= len(r["tokens"]) <= cap or r["stop"] not in ("eos", "limit")
                or not 0 <= t.get("draft_n_accepted", 0) <= t.get("draft_n", 0)
                or t["predicted_ms"] < 0 or (t["predicted_ms"] == 0 and len(r["tokens"]) > 1)):
            raise ValueError(f"Bad response at {slot}")


def check_stage(root, stage, selected=None):
    rows, servers = responses(root, stage)
    check_matrix(rows, stage, selected)
    folder = root / stage
    meta, cfg = read(folder / "provenance.json"), read(folder / "stage.json")
    if (cfg != meta["config"] or cfg["stage"] != stage or cfg["modes"] != methods(stage, selected)
            or cfg["requests"] != len(rows) or cfg["selected"] != selected
            or meta["protocol_sha256"] != protocol_sha256(PROTOCOL) or meta["humaneval"] != sha(human.INDEX)
            or meta["dspark"] != sha(DSPARK) or meta["engine"]["sources"] != sources()
            or meta["inputs"] != expected_inputs()):
        raise ValueError(f"Unexpected provenance or schedule in {stage}")
    by = defaultdict(list)
    for r in rows:
        by[r["tag"]].append(r)
    for tag, batch in by.items():
        server = servers[tag]
        if (len({(r["split"], r["rep"], r["block"], r["mode"]) for r in batch}) != 1
                or abs(tps(batch)-server["tps"]) > 1e-8
                or draft_counts(batch)[1:] != (server["draft_n"], server["accepted"])):
            raise ValueError(f"Bad counters for {tag}")
    if len(by) != len(list(schedule(stage, selected))):
        raise ValueError(f"Wrong number of server starts in {stage}")
    return rows, servers, meta


def audit_traces(folder, rows, servers, selected):
    """Align the choices and acceptances with committed output, skipping only warmup."""
    vocab = vocabulary_ids(QWEN_ARTIFACTS)
    by, first, data = defaultdict(list), defaultdict(dict), {}
    labels = {"teacher-host": "teacher", OLD: "round", "transfer": "round"}
    if selected:
        labels["shadow"] = selected["fixed"]
    for row in rows:
        mode = row["mode"]
        if (mode in HEADS+ROUTED+("teacher",) or mode in labels or
                (folder.name == "verify" and mode == STOCK)):
            by[row["tag"]].append(row)
    with zipfile.ZipFile(folder / "rounds.zip") as archive:
        assert sorted(archive.namelist()) == sorted(t + ".events" for t in by)
        for tag, batch in by.items():
            stream = np.frombuffer(archive.read(tag + ".events"), dtype=EVENT)
            mode = batch[0]["mode"]
            actual = labels.get(mode, mode)
            check_trace(stream, actual, [servers[tag]["warm"], *batch], vocab)
            if folder.name in ("teacher", "verify"):
                data[tag] = stream
            if actual not in ROUTED and mode != "shadow":
                continue
            for i, row in enumerate(batch, 1):
                ev = stream[stream["request"] == i]
                if row["split"] == "dev":
                    continue
                pos = ev["pos"] - row["timings"]["prompt_n"]
                counts = np.diff(pos)-1
                last = row["timings"].get("draft_n_accepted", 0) - int(counts.sum())
                if len(ev):
                    assert 0 <= last <= 4
                    counts = np.append(counts, last)
                    if mode == "once":
                        assert not np.any(ev["decision_us"][1:])
                    if mode in ROUTED:
                        first[key(row)][mode] = ev[0].copy()
                else:
                    assert last == 0
                for e, anchor, count in zip(ev, pos, counts, strict=True):
                    observed = row["tokens"][anchor+1:anchor+1+count]
                    assert observed == e["ids"][e["chosen"], :len(observed)].tolist()
                data[mode, key(row)] = (ev["chosen"].copy(), ev["decision_us"].copy(), pos, counts)
    for record in first.values():
        if "once" in record and "round" in record:
            a, b = record["once"], record["round"]
            assert a["chosen"] == b["chosen"] and np.array_equal(a["ids"], b["ids"])
            for event in record.values():
                assert a["pos"] == event["pos"] and a["anchor"] == event["anchor"]
                np.testing.assert_allclose(a["score"], event["score"], rtol=0, atol=2e-5)
    return data


def audit_debug(rows, events):
    """Recheck the native Full proposals with and without the teacher's extra graphs."""
    groups = defaultdict(list)
    for r in rows:
        groups[r["mode"]].append(r)
    ref = groups[STOCK]
    stock = events[ref[0]["tag"]]
    teacher = events[groups["teacher"][0]["tag"]]
    for mode in ("full", "teacher", "teacher-host"):
        candidate = groups[mode]
        assert not differences(candidate, ref)
        ev = events[candidate[0]["tag"]]
        for field in ("pos", "request", "anchor"):
            assert np.array_equal(ev[field], stock[field])
        assert np.array_equal(ev["ids"][:, 0], stock["ids"][:, 0])
        if mode == "teacher-host":
            assert np.array_equal(ev["ids"], teacher["ids"])
    return len(stock)


def audit_teacher(folder, rows, events):
    """Rebuild the interval labels and check the membership counts from saved IDs."""
    groups = defaultdict(list)
    for row in rows:
        groups[row["tag"]].append(row)
    labels = {}
    for split in ("train", "cal"):
        kept = []
        table = ["block\tposition\tid\tanchor_index\t" + "\t".join(HEADS) + "\tincluded"]
        for tag, batch in groups.items():
            if batch[0]["split"] != split:
                continue
            for e in events[tag]:
                if e["request"] == 0:
                    continue
                row = batch[e["request"] - 1]
                anchor = int(e["pos"]) - row["timings"]["prompt_n"]
                truth = row["tokens"][anchor + 1:anchor + 5]
                targets = [bounds(h, truth) for h in e["ids"]]
                include = targets[0][0] == targets[0][1]
                if include:
                    kept.append(targets)
                values = [f"{a}:{b}" for a, b in targets]
                table.append("\t".join(map(str, (row["block"], row["position"], row["id"], anchor,
                                                  *values, int(include)))))
        with gzip.open(folder / f"{split}-labels.tsv.gz", "rt") as stream:
            assert table == stream.read().splitlines()
        y = labels[split] = np.asarray(kept, dtype=np.int8)
        summary = read(folder / f"{split}-labels.json")
        assert summary["used"] == len(kept) and summary["rounds"] == len(table)-1
        assert summary["requests"] == sum(r["split"] == split for r in rows)
        assert summary["mean_bounds"] == y.mean(axis=0).tolist()
        assert summary["censored_heads"] == (y[:, :, 0] != y[:, :, 1]).sum(0).tolist()
    assert selection_errors(folder, rows, archived_events=events) == read(folder / "selector.json")
    return labels["cal"]


def decisions(group, events, sections):
    choices, accepted, regions = Counter(), Counter(), defaultdict(Counter)
    tasks = defaultdict(Counter)
    changes, changed, duration, seen = 0, 0, 0., 0
    for row in group:
        ids, us, offsets, counts = events[row["mode"], key(row)]
        switches = int(np.count_nonzero(np.diff(ids)))
        changes += switches
        changed += int(switches > 0)
        seen += int(len(ids) > 0)
        duration += float(us.astype("f8").sum())
        segments = sections.get((row["mode"], row["id"])) if row["rep"] == 0 else None
        for h, off, n in zip(ids, offsets, counts, strict=True):
            head = HEADS[h]
            choices[head] += 1
            tasks[row["id"].split("/", 1)[0]][head] += 1
            accepted[head] += int(n)
            if segments is not None:
                section = next((region for region, (lo, hi) in segments.items() if lo <= off+1 < hi),
                               "unclassified")
                regions[section][head] += 1
    rounds = sum(choices.values())
    assert (rounds, sum(accepted.values())) == (draft_counts(group)[0], draft_counts(group)[2])
    return dict(choices=dict(choices), accepted_by_head=dict(accepted), switches=changes,
                switched_responses=changed, with_draft=seen, mean_decision_us=duration/rounds if rounds else None,
                first_pass_regions={r: dict(c) for r, c in regions.items()},
                by_task={t: dict(c) for t, c in tasks.items()})


def differences(group, ar):
    reference = {key(r): r for r in ar}
    records = []
    for r in group:
        ref = reference[key(r)]
        a, b = ref["tokens"], r["tokens"]
        if a == b and ref["stop"] == r["stop"]:
            continue
        i = next((i for i, (x, y) in enumerate(zip(a, b)) if x != y), min(len(a), len(b)))
        records.append(dict(id=r["id"], rep=r["rep"], first_token=i+1 if a != b else None,
                            ar_token=a[i] if i < len(a) else None, token=b[i] if i < len(b) else None,
                            ar_length=len(a), length=len(b), ar_stop=ref["stop"], stop=r["stop"]))
    return records


def pairs(selected, available):
    fixed = selected["fixed"]
    comparisons = [("H1", selected["compact"], "full"), ("H2", "round", fixed),
                   ("H3", "round", "once"), ("H4", "round", STOCK), ("H5", "round", OLD),
                   ("engine", "full", STOCK), ("fixed_stock", fixed, STOCK),
                   ("general", "round", "general"), ("specialists", "specialists", selected["fixed8"])]
    comparisons += [(h+"_full", h, "full") for h in HEADS[1:]]
    comparisons += [("vs_"+m, "round", m) for m in ("ar", "fr32", "python", "ngram-2-4", "dspark-3", "eagle3-1")]
    return [(label, a, b) for label, a, b in comparisons if a in available and b in available]


def evaluate_panel(rows, selected, events, quality):
    by = defaultdict(list)
    for row in rows:
        by[row["mode"]].append(row)
    ar = by["ar"]
    keep = {r["id"] for r in ar}
    assert len(ar) == 2*len(keep)
    quality = [r for r in quality if r["id"] in keep]
    sections = {(r["mode"], r["id"]): r.get("segments") for r in quality}
    methods_summary, families = {}, defaultdict(dict)
    for mode, group in by.items():
        result = summarize_method(group, ar)
        result["differences"] = differences(group, ar)
        result["limited"] = sum(r["stop"] == "limit" for r in group)
        if result["tokens_per_round"] is not None:
            result["round_ms"] = 1000*result["decode_s"]/result["rounds"]
            result["accepted_per_round"] = result["accepted"]/result["rounds"]
        if mode in ROUTED or mode == OLD:
            result.update(decisions(group, events, sections))
        methods_summary[mode] = result
        for family in sorted({r["family"] for r in group}):
            sub = [r for r in group if r["family"] == family]
            families[family][mode] = tps(sub)
    draws = resample(len({r["block"] for r in ar}))
    contrasts = {}
    for label, a, b in pairs(selected, by):
        comp = paired(by[a], by[b], draws)
        comp["both_match_ar"] = not (methods_summary[a]["mismatched_pairs"] or
                                    methods_summary[b]["mismatched_pairs"])
        comp["positive"] = comp["both_match_ar"] and comp["ci95_pct"][0] > 0
        comp["meets_target"] = comp["positive"] and comp["delta_pct"] >= 3
        contrasts[label] = comp
    return dict(prompts=len(keep), methods=methods_summary, comparisons=contrasts,
                quality=summarize(quality), families=dict(families))


def read_quality(folder, rows):
    with gzip.open(folder / "quality.jsonl.gz", "rt") as stream:
        scores = [json.loads(line) for line in stream]
    for r, q in zip((r for r in rows if r["rep"] == 0), scores, strict=True):
        assert all(r[k] == q[k] for k in ("id", "block", "position", "rep", "family", "mode", "stop", "split"))
    assert summarize(scores) == read(folder / "quality.json")
    return scores


def rescore(root, cache, source):
    """Optional independent first-pass checks using the pinned tokenizer and references."""
    from evaluation.quality import evaluate
    from .run import load_inputs
    from .assets import verify_files

    verify_files(cache, {k: v for k, v in expected_inputs().items()
                         if k.startswith("inputs/") or k.endswith("tokenizer.json")})
    for stage in PANELS:
        folder = root / stage
        if not folder.exists():
            continue
        rows, _ = responses(root, stage)
        tok, groups = load_inputs(cache, "python" if stage == "humaneval" else "main", source)
        prompts = [p for (s, _), group in groups.items() if s == stage for p in group]
        refs = ({p["id"]: None for p in prompts} if stage == "humaneval"
                else read(cache / "inputs" / (stage + "-refs.json")))
        actual = evaluate([r for r in rows if r["rep"] == 0], prompts, refs, tok)
        assert actual == read_quality(folder, rows)
        print(stage, len(actual), "first-pass scores verified")


def subsets(stage, rows):
    if stage == "test":
        yield "test", rows
        yield "subset108", [r for r in rows if not r["id"].startswith("flores-es-de/")]
    elif stage == "humaneval":
        history = {i["id"]: i["history"] for i in human.index()}
        for panel in human.PANELS:
            yield "python_"+panel, [r for r in rows if human.in_panel(history[r["id"]], panel)]
    elif stage == "mixed":
        yield stage, rows


def verify_manifest(result, policy, record):
    expected = {"evidence/" + str(f.relative_to(result / "data")) for stage in STAGES[record["launch"]]
                for f in (result / "data" / stage).rglob("*") if f.is_file()}
    if record["launch"] == "learn":
        expected.update("policy/" + f for f in ("model.json", "router.bin", "engine.json",
                                                "locked.json", "selection.json"))
    if set(record["files"]) != expected:
        raise ValueError(f"Incomplete manifest for {record['launch']}")
    for name, digest in record["files"].items():
        prefix, rel = name.split("/", 1)
        if prefix == "policy":
            f = policy / rel
        elif prefix == "evidence":
            f = result / "data" / rel
        else:
            raise ValueError(f"Unknown evidence path {name}")
        if sha(f) != digest:
            raise ValueError(f"Bad evidence hash {name}")


def calibration(rows, selected, events, ar):
    groups = defaultdict(list)
    for row in rows:
        if row["split"] == "cal":
            groups[row["mode"]].append(row)
    summary = {}
    for mode, group in groups.items():
        n, proposed, accepted = draft_counts(group)
        stat = dict(tps=tps(group), responses=len(group), rounds=n, proposed=proposed, accepted=accepted,
                    ms_per_round=sum(r["timings"]["predicted_ms"] for r in group)/n,
                    tokens_per_round=sum(len(r["tokens"])-1 for r in group)/n,
                    differences=differences(group, ar))
        if (mode, key(group[0])) in events:
            stat.update(decisions(group, events, {}))
        summary[mode] = stat
    fixed = selected["fixed"]
    assert not differences(groups["shadow"], groups[fixed])
    return dict(methods=summary, gains_pct={ref: 100*(tps(groups["round"])/tps(groups[ref])-1)
                                           for ref in (fixed, STOCK, "transfer", "once")},
                shadow_overhead_ms=summary["shadow"]["ms_per_round"] - summary[fixed]["ms_per_round"])


def replay(result=RESULTS, policy=POLICY):
    if not __debug__:
        raise RuntimeError("Enable assertions for the replay")
    runs = read(result / "runs.json")
    root = result / "data"
    stages = [s for launch in runs for s in STAGES[launch]]
    assert list(runs) == list(STAGES)[:len(runs)] and "pilot" in runs
    for launch, record in runs.items():
        assert launch == record["launch"]
        verify_manifest(result, policy, record)
    lock = validate_locked(policy) if "learn" in runs else None
    selected = lock["selected"] if lock else None
    header = read(root / "verify/provenance.json")
    out = dict(seed=SEED, resamples=RESAMPLES, selected=selected, panels={})
    for stage in stages:
        uses_model = stage in PANELS or stage == "train"
        cfg = selected if uses_model else None
        rows, servers, meta = check_stage(root, stage, cfg)
        rec = runs[meta["launch"]]
        assert stage in STAGES[meta["launch"]]
        assert (rec["run"], rec["commit"], rec["experiment"]) == (
            meta["run"], meta["revision"], meta["experiment"])
        for field in ("hardware", "macos", "python", "packages", "inputs", "engine", "node", "compiler"):
            assert header[field] == meta[field], (field, stage)
        if uses_model:
            assert read(policy / "engine.json") == meta["engine"]
            assert meta["config"]["policy_sha256"] == lock["weights_sha256"]
        folder = root / stage
        events = audit_traces(folder, rows, servers, cfg)
        if stage == "verify":
            checks = read(folder / "verification.json")
            assert audit_debug(rows, events) == checks["all_rounds"]
            assert checks["cpu_ids"] == 240 and checks["cpu_mismatches"] == checks["full_proposal_mismatches"] == 0
            assert checks["top16_sets_verified"] == 240 and checks["pair_scores_verified"] == 61440
            assert len(checks["cpu_checks"]) == 60 and all(r["metal"] == r["cpu"] for r in checks["cpu_checks"])
            assert {r["request"] for r in checks["cpu_checks"]} == set(range(1, 6))
        if stage == "pilot":
            out["pilot"] = read(folder / "summary.json")["scores"]
        if stage == "calibrate":
            selection = select(rows)
            assert selection == read(folder / "selection.json") == read(policy / "selection.json")
            out["calibration"] = selection
            ar = [r for r in rows if r["mode"] == "ar"]
            out["calibration_differences"] = {m: differences([r for r in rows if r["mode"] == m],
                                                            ar)
                                                for m in methods(stage) if m != "ar"}
        if stage == "teacher":
            targets = audit_teacher(folder, rows, events)
            assert oracle(targets, selection["prices_ms"]) == read(root / "train/oracle.json")
        if stage == "train":
            model = read(folder / "model.json")
            assert model == read(policy / "model.json") and read(folder / "locked.json") == lock
            assert read(folder / "validation.json")["disagreements"] == 0
            best = max(model["checkpoints"], key=lambda item: item["proxy_ratio"])
            assert best["epoch"] == model["epoch"] and best["rate"] == model["policy"]["lambda"]
            assert model["policy"]["prices_ms"] == selection["prices_ms"]
            for split, name in (("train", "train_examples"), ("cal", "calibration_examples")):
                labels = read(root / "teacher" / (split + "-labels.json"))
                assert labels["used"] == model[name]
                assert labels["matrix_sha256"] == model["dependencies"][split + ".npz"]
            out["validation"] = calibration(rows, selected, events, ar)
        if stage in PANELS:
            assert meta["locked_sha256"] == sha(policy / "locked.json")
            quality = read_quality(folder, rows)
            for name, subset in subsets(stage, rows):
                out["panels"][name] = evaluate_panel(subset, selected, events, quality)
    return out


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=RESULTS)
    parser.add_argument("--policy", type=Path, default=POLICY)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--rescore", type=Path, metavar="QWEN_CACHE")
    parser.add_argument("--source", type=Path, default=ROOT / "tmp/inputs-cache/HumanEval.jsonl.gz")
    args = parser.parse_args()
    summary = replay(args.results, args.policy)
    if args.rescore:
        rescore(args.results / "data", args.rescore, args.source)
    for panel, stats in summary["panels"].items():
        print(panel, stats["prompts"], "prompts")
        for label, c in stats["comparisons"].items():
            if label.startswith("H"):
                lo, hi = c["ci95_pct"]
                print(label, c["candidate"], "vs", c["reference"], f"{c['delta_pct']:+.3f}% [{lo:+.3f}, {hi:+.3f}]",
                      "match" if c["both_match_ar"] else "different")
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        save(args.out, summary)
    elif (args.results / "summary.json").exists():
        # JSON encoding converts mapping subclasses such as Counter to objects.
        expected = read(args.results / "summary.json")
        assert json.loads(json.dumps(summary, allow_nan=False)) == expected, "Stored summary does not match replay"
        print("Recomputed all stored timings, choices and paired estimates.")
