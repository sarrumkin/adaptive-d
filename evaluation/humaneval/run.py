"""One sequential local ORX run. Read models from the cache, write only to the snapshot."""
import argparse
import fcntl
import gzip
import json
import os
from pathlib import Path
import platform
import subprocess
import tempfile

import numpy as np
import tokenizers

from src import QWEN_ARTIFACTS
from ..comparisons import SEED, RESAMPLES
from ..design import DSPARK_RESULTS, ROOT, protocol_sha256, read, save, sha
from ..study import measure, report
from ..traces import HEADS, ROUTED, read_trace, vocabulary_ids
from .analyze import analyze, check_response
from .design import METHODS, schedule
from .panel import INDEX, SOURCE, index, load_inputs


def qwen_assets(work):
    previous = read(DSPARK_RESULTS / "data/test/provenance.json")
    expected = {k: v for k, v in previous["input_hashes"].items() if not k.startswith("inputs/")}
    bins = {p.name: sha(p) for p in (work / "metal/bin").iterdir()
            if p.is_file() and not p.is_symlink() and (p.suffix == ".dylib" or p.name == "llama-server")}
    if bins != previous["binaries"]:
        raise ValueError("Metal build differs from the calibrated engine")
    for path, digest in expected.items():
        if sha(work / path) != digest:
            raise ValueError(f"Unexpected asset {path}")
    lock = read(DSPARK_RESULTS / "locked.json")
    model = QWEN_ARTIFACTS / "router/router.bin"
    assert sha(model) == lock["weights_sha256"]
    assert sha(DSPARK_RESULTS / "data/calibrate/selection.json") == lock["selection_sha256"]
    selected = lock["selected"]
    assert METHODS == ("ar", *(selected[f] for f in ("ngram", "dspark", "dflash2", "eagle3",
                                                       "fixed", "fixed8")), "once", "round")
    return model, dict(engine=lock["engine"], policy=lock["policy"], selected=selected, binaries=bins,
                       inputs=expected, weights=sha(model), calibration=lock["selection_sha256"])


def qwen_setup(work, source, out):
    inputs, tok = load_inputs(source, work)
    model, assets = qwen_assets(work)
    vocab = vocabulary_ids(work)

    def cell(job, prompts):
        rows, meta = measure(work, out, tok, vocab, model, "humaneval", job, prompts)
        events = read_trace(out / (meta["tag"] + ".events")) if job[-1] in HEADS + ROUTED else None
        for n, row in enumerate(rows, 1):
            row["heads"] = [] if events is None else events["chosen"][events["request"] == n].tolist()
        return rows, meta

    return inputs, index(), assets, cell


def checkpoint(path, rows):
    with gzip.open(path, "wt", encoding="utf-8") as stream:
        for r in rows:
            print(json.dumps(r, separators=(",", ":"), allow_nan=False), file=stream)


def benchmark(out, model, methods, reference, inputs, panel, assets, cell, protocol="humaneval-qwen.md"):
    count = 2 * len(inputs) * len(methods)
    hardware = subprocess.check_output(["sysctl", "-n", "machdep.cpu.brand_string"], text=True).strip()
    assert hardware == "Apple M1 Pro"
    state = dict(model=model, methods=methods, primary=reference, requests=count, run=os.getenv("ORX_RUN_ID"),
                 revision=os.getenv("ORX_COMMIT"), experiment=os.getenv("ORX_EXPERIMENT"), hardware=hardware,
                 macos=platform.mac_ver()[0], python=platform.python_version(), numpy=np.__version__,
                 tokenizers=tokenizers.__version__, source=SOURCE, index_sha256=sha(INDEX), assets=assets,
                 protocol_sha256=protocol_sha256(protocol), seed=SEED, resamples=RESAMPLES)
    save(out / "provenance.json", state)
    print("HumanEval", json.dumps(state))
    report(phase="setup", step=1, of=1, unit="checks")
    # Use one calibration task for an unscored end-to-end equivalence check.
    check = next(p for p, r in zip(inputs, panel, strict=True) if r["history"] == "cal")
    smoke = []
    report(phase="check", step=0, of=len(methods), unit="methods")
    for i, method in enumerate(methods, 1):
        batch, _ = cell(("check", 0, 0, method), [check])
        row, = batch
        check_response(row)
        smoke.append(row)
        print("precheck", method, row["id"], "same tokens", row["tokens"] == smoke[0]["tokens"],
              "same stop", row["stop"] == smoke[0]["stop"])
        report(phase="check", step=i, of=len(methods), unit="methods")
    checkpoint(out / "check.jsonl.gz", smoke)
    collected, servers = [], []
    report(phase="eval", step=0, of=count, unit="requests")
    for job in schedule(methods):
        batch, meta = cell(job, [r for r in inputs if r["block"] == job[2]])
        for r in batch:
            check_response(r)
        # Flush each completed server session. Never count partial attempts.
        with (out / "responses.jsonl").open("a") as stream:
            for r in batch:
                print(json.dumps(r, separators=(",", ":"), allow_nan=False), file=stream)
        servers.append(meta)
        collected += batch
        report(phase="eval", step=len(collected), of=count, unit="requests",
               m={job[-1].replace("-", "_") + "_tps": meta["tps"]})
    report(phase="audit", step=0, of=1, unit="checks")
    checkpoint(out / "responses.jsonl.gz", collected)
    checkpoint(out / "servers.jsonl.gz", servers)
    result = analyze(collected, methods, panel)
    assert result["all"]["methods"]["ngram-2-4"]["proposed"] > 0
    save(out / "summary.json", result)
    for name, summary in result.items():
        print(name, "tasks", summary["tasks"])
        for method, row in summary["methods"].items():
            print(name, method, "TPS", row["tps"], "ID mismatch", row["mismatched_ids"],
                  "stop mismatch", row["mismatched_stops"], "limits", row["limits"])
        for method, pair in summary["contrasts"].items():
            print(name, "round vs", method, pair["delta_pct"], "CI95", pair["ci95_pct"])
    key = result["heldout"]
    primary = key["contrasts"][reference]
    print("completed", len(collected), "of", count)
    report(phase="audit", step=1, of=1, unit="checks",
           m=dict(gain=primary["delta_pct"], low=primary["ci95_pct"][0], high=primary["ci95_pct"][1],
                  mismatches=key["methods"]["round"]["mismatched_pairs"]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work", type=Path, required=True)
    parser.add_argument("--source", type=Path, default=ROOT / "build/humaneval/HumanEval.jsonl.gz")
    args = parser.parse_args()
    if not __debug__:
        raise RuntimeError("Enable assertions for timing checks")
    lock_path = Path(tempfile.gettempdir()) / "adaptive-dspark-humaneval.lock"
    with lock_path.open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        report(phase="setup", step=0, of=1, unit="checks")
        out = ROOT / "build/measurement"
        out.mkdir(parents=True, exist_ok=False)
        benchmark(out, "Qwen3-1.7B Q8_0", METHODS, "fr32", *qwen_setup(args.work.resolve(), args.source, out))


if __name__ == "__main__":
    main()
