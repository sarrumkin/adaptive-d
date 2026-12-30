"""Run a committed DFlash2 stage in an isolated local ORX snapshot."""
import argparse
from collections import defaultdict
import json
from pathlib import Path
import shutil
import zipfile

from tokenizers import Tokenizer

from evaluation import quality
from evaluation.design import DEV, ROOT, read, save, sha
from evaluation.engine import input_row, ready, tps
from evaluation.humaneval import panel as human
from evaluation.reproduce import export_stage
from evaluation.study import measure, report
from evaluation.traces import read_trace, vocabulary_ids
from training.labels import examples
from training.qwen import validate_policy
from .assets import prepare, validate_locked
from .design import (MAGIC, PANELS, POLICY, STAGES, fixed_lock, methods, requests,
                     runtime, schedule, select)
from .fit import fit
from .verify import selection_errors, verify

OUTPUT = ROOT / "build/adaptive-dflash2"
EXTRAS = {"teacher": ("train-labels.tsv.gz", "cal-labels.tsv.gz", "selector.json", "top16.npz"),
          "train": ("oracle.json", "transfer.json", "locked.json")}


def load_inputs(work, launch, source):
    tok = Tokenizer.from_file(str(work / "models/tokenizer/tokenizer.json"))
    groups = defaultdict(list)
    if launch == "python":
        data, _ = human.load_inputs(source, work)
        for row in data:
            groups["humaneval", row["block"]].append(row)
    else:
        for split in {"pilot": ["cal"], "learn": ["train", "cal"], "main": ["test", "mixed"]}[launch]:
            for row in read(work / "inputs" / (split + ".json")):
                groups[split, row["block"]].append(row)
    groups["dev", 0] = [dict(input_row(tok, text, i), block=0) for i, text in enumerate(DEV)]
    for batch in groups.values():
        assert [p["position"] for p in batch] == list(range(len(batch)))
    return tok, groups


def summary(rows, stage, planned):
    assert len(rows) == planned
    groups = defaultdict(list)
    for r in rows:
        if stage == "verify" or r["split"] != "dev":
            groups[r["mode"]].append(r)
    scores = {}
    for mode, group in groups.items():
        scores[mode] = dict(tps=tps(group), n=len(group))
        print("pooled", stage, mode, f"{tps(group):.5f}", "n", len(group))
    return dict(completed=len(rows), planned=planned, scores=scores)


def audit(work, out, stage, rows, groups, tok):
    if stage == "verify":
        result = verify(work, out, rows, groups["dev", 0])
        save(out / "verification.json", result)
        print("stock parity", result["all_rounds"], "rounds, CPU mismatches", result["cpu_mismatches"],
              "of", result["cpu_ids"], "pair error", max(r["pair_delta"] for r in result["cpu_checks"]))
        assert result["cpu_mismatches"] == 0
    if stage == "calibrate":
        selection = select(rows)
        print("calibrated", selection["selected"], selection["prices_ms"])
        save(out / "selection.json", selection)
    if stage == "teacher":
        for split in ("train", "cal"):
            sample = [r for r in rows if r["split"] == split]
            save(out / f"{split}-labels.json", examples(out, split, sample))
        save(out / "selector.json", selection_errors(out, rows))
    if stage == "train":
        result = validate_policy(out, rows, magic=MAGIC)
        first = {}
        for mode in ("once", "round"):
            for tag in {r["tag"] for r in rows if r["split"] == "cal" and r["mode"] == mode}:
                events = read_trace(out / (tag + ".events"))
                for i, row in enumerate((r for r in rows if r["tag"] == tag), 1):
                    chosen = events["chosen"][events["request"] == i]
                    if len(chosen):
                        first.setdefault(row["id"], {})[mode] = int(chosen[0])
        result["paired_first"] = sum(len(d) == 2 for d in first.values())
        result["different_first"] = [key for key, d in first.items() if len(set(d.values())) > 1]
        assert result["paired_first"] == 60 and not result["different_first"]
        save(out / "validation.json", result)
        save(out / "locked.json", fixed_lock(read(out / "model.json"), read(out.parent / "calibrate/selection.json")))
    if stage in PANELS:
        prompts = [p for (split, _), batch in groups.items() if split == stage for p in batch]
        refs = ({p["id"]: None for p in prompts} if stage == "humaneval"
                else read(work / "inputs" / (stage + "-refs.json")))
        records = quality.evaluate([r for r in rows if r["rep"] == 0], prompts, refs, tok)
        save(out / "quality.json", quality.summarize(records))
        import gzip
        raw = "".join(json.dumps(r, separators=(",", ":"))+"\n" for r in records).encode()
        (out / "quality.jsonl.gz").write_bytes(gzip.compress(raw, mtime=0))


def publish_stage(out, dest, rows):
    """Package sufficient statistics, accepted attempts and trace evidence, never model states."""
    export_stage(out, dest)
    stage = out.name
    extras = list(EXTRAS.get(stage, ()))
    if stage in PANELS:
        extras.extend(("quality.json", "quality.jsonl.gz"))
    for name in extras:
        shutil.copyfile(out / name, dest / name)
    path = dest / "rounds.zip"
    if not path.exists():
        tags = {r["tag"] for r in rows}
        with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as z:
            for file in sorted(out.glob("*.events")):
                if file.stem in tags:
                    z.write(file, file.name)


def execute(stage, work, raw, evidence, info, groups, tok, vocab, model, selected):
    out = raw / stage
    out.mkdir()
    if stage == "train":
        ready()
        report(phase="train", step=0, of=16, unit="epochs")
        model = fit(raw / "calibrate", raw / "teacher", out, report)
        selected = read(raw / "calibrate/selection.json")["selected"]
    jobs = list(schedule(stage, selected))
    count = requests(stage, selected)
    assert sum(len(groups[s, b]) for s, _, b, _ in jobs) == count
    config = dict(stage=stage, modes=methods(stage, selected), requests=count, selected=selected,
                  policy_sha256=sha(model["weights"]) if "weights" in model else None)
    save(out / "stage.json", config)
    save(out / "provenance.json", {**info, "config": config})
    phase = "validation" if stage == "train" else stage
    report(phase=phase, step=0, of=count, unit="requests")
    rows = []
    with (out / "responses.jsonl").open("x") as stream:
        for job in jobs:
            split, _, block, mode = job
            records, _ = measure(work, out, tok, vocab, model, stage, job, groups[split, block], runtime=runtime)
            for record in records:
                stream.write(json.dumps(record, separators=(",", ":"), allow_nan=False) + "\n")
            stream.flush()
            rows.extend(records)
            metrics = {}
            if split != "dev":
                pool = [r for r in rows if r["mode"] == mode and r["split"] == split]
                metrics[f"{phase}_{mode.replace('-', '_')}_tps"] = tps(pool)
            report(phase=phase, step=len(rows), of=count, unit="requests", m=metrics)
    audit(work, out, stage, rows, groups, tok)
    result = summary(rows, stage, count)
    save(out / "summary.json", result)
    publish_stage(out, evidence / stage, rows)
    stats = result["scores"]
    if "round" in stats and selected is not None:
        delta = 100*(stats["round"]["tps"]/stats[selected["fixed"]]["tps"]-1)
        report(phase=phase, step=count, of=count, unit="requests", m={f"{phase}_gain_pct": delta})
        print(stage, "Round vs", selected["fixed"], f"{delta:+.4f}%")
    print("verified", stage, count, "responses", flush=True)


def run(launch, work, cache, source):
    if not __debug__:
        raise RuntimeError("The study requires assertions")
    report(phase="setup", step=0, of=1, unit="checks")
    ready()
    work, info = prepare(work, cache, launch)
    print("engine", work, info["hardware"], info["run"], info["revision"], flush=True)
    raw, evidence = OUTPUT / "raw", OUTPUT / "evidence"
    raw.mkdir(parents=True, exist_ok=False)
    evidence.mkdir()
    model, selected = {}, None
    if launch in ("main", "python"):
        lock = validate_locked()
        selected = lock["selected"]
        model = {"weights": POLICY / "router.bin"}
        info["locked_sha256"] = sha(POLICY / "locked.json")
        if read(POLICY / "engine.json") != info["engine"]:
            raise ValueError("This benchmark requires the same build as training")
    tok, groups = load_inputs(work, launch, source)
    vocab = vocabulary_ids(work)
    report(phase="setup", step=1, of=1, unit="checks")
    for stage in STAGES[launch]:
        execute(stage, work, raw, evidence, info, groups, tok, vocab, model, selected)
    report(phase="audit", step=0, of=1, unit="checks")
    if launch == "learn":
        dest = OUTPUT / "policy"
        dest.mkdir()
        for name in ("model.json", "router.bin", "locked.json"):
            shutil.copyfile(raw / "train" / name, dest / name)
        shutil.copyfile(raw / "calibrate/selection.json", dest / "selection.json")
        save(dest / "engine.json", info["engine"])
        validate_locked(dest)
    saved = {str(f.relative_to(OUTPUT)): sha(f) for d in (evidence, OUTPUT / "policy")
             for f in sorted(d.rglob("*")) if f.is_file()}
    save(OUTPUT / "manifest.json", dict(run=info["run"], experiment=info["experiment"],
                                       commit=info["revision"], launch=launch, files=saved))
    print("evidence", str(OUTPUT / "manifest.json"), flush=True)
    report(phase="audit", step=1, of=1, unit="checks")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("launch", choices=STAGES)
    parser.add_argument("--work", type=Path, required=True)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--source", type=Path, required=True)
    args = parser.parse_args()
    run(args.launch, args.work.resolve(), args.cache.resolve(), args.source)
