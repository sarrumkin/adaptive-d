"""Audit ORX measurements and teacher bounds using only Python's standard library."""
from collections import Counter, defaultdict
import csv
import gzip
import hashlib
import json
from pathlib import Path
import struct
import zipfile

ROOT = Path(__file__).resolve().parent
HEADS = ("full", "fr32", "russian", "python", "spanish")
# request, position, anchor, chosen head, 5 x 4 proposals, 5 scores and decision time
EVENT = struct.Struct("<24i6f")


def read(path):
    return json.loads(path.read_bytes())


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def teacher_labels(path, rows):
    """Compute each surviving prefix independently from the IDs printed by the server."""
    result = {}
    groups = defaultdict(list)
    for row in rows:
        groups[row["tag"]].append(row)
    for split in ("train", "cal"):
        counts = Counter()
        known = Counter()
        rescue = Counter()
        with gzip.open(path / f"{split}-labels.tsv.gz", "rt") as stream, \
                zipfile.ZipFile(path / "rounds.zip") as archive:
            labels = csv.DictReader(stream, delimiter="\t")
            for tag, requests in groups.items():
                if requests[0]["split"] != split:
                    continue
                next_offset = Counter()
                for event in EVENT.iter_unpack(archive.read(tag + ".events")):
                    request, pos, anchor, chosen = event[:4]
                    if request == 0:
                        continue
                    response = requests[request-1]
                    output = response["tokens"]
                    offset = pos - response["timings"]["prompt_n"]
                    assert output[offset] == anchor and chosen == 0 and offset == next_offset[request]
                    row = next(labels)
                    assert row["id"] == response["id"] and int(row["anchor_index"]) == offset
                    assert int(row["block"]) == response["block"] and int(row["position"]) == request-1
                    seen = output[offset+1:offset+5]
                    bounds = []
                    for h, name in enumerate(HEADS):
                        proposed = event[4+4*h:8+4*h]
                        mismatch = next((j for j, token in enumerate(seen) if proposed[j] != token), None)
                        lo, hi = (len(seen), 4) if mismatch is None else (mismatch, mismatch)
                        assert row[name] == f"{lo}:{hi}"
                        bounds.append((lo, hi))
                    full = bounds[0]
                    counts["rounds"] += 1
                    exact = full[0] == full[1]
                    assert int(row["included"]) == int(exact)
                    next_offset[request] = offset + full[0] + 1
                    if not exact:
                        continue
                    counts["used"] += 1
                    # The archived LFM teacher required K+1 tokens *after* the anchor.
                    if len(output) - offset - 1 < 5:
                        counts["short_terminal"] += 1
                    if full[0] < 4:
                        for name, (lo, hi) in zip(HEADS[1:], bounds[1:]):
                            if hi < 4 or lo == 4:
                                known[name] += 1
                                rescue[name] += int(lo == 4)
            assert next(labels, None) is None
        stats = read(path / f"{split}-labels.json")
        assert counts["rounds"] == stats["rounds"] and counts["used"] == stats["used"]
        result[split] = {**counts, "rescue_at_4": {
            h: dict(positive=rescue[h], observable=known[h]) for h in HEADS[1:]}}
    return result


def audit(stage, meta):
    path = ROOT / "data" / stage
    for filename, expected in meta["sha256"].items():
        assert digest(path / filename) == expected, filename
    run = read(path / "provenance.json")
    config = read(path / "stage.json")
    assert run["config"] == config and config["modes"] == meta["conditions"]
    assert run["run"] == meta["run"] and run["revision"] == meta["commit"]
    assert digest(ROOT / "data/panel.tsv") == config["panel_sha256"]
    log = (path / "run.log").read_text()
    with gzip.open(path / "responses.jsonl.gz", "rt") as f:
        rows = [json.loads(line) for line in f]
    n = len(rows)
    assert n == config["requests"] == meta["completed"] == meta["planned"]
    assert meta["status"] == "done" and f"completed {n} of {n}" in log and meta["commit"] in log
    with gzip.open(path / "servers.json.gz") as f:
        servers = json.load(f)
    assert [s["tag"] for s in servers if not s["included"]] == meta["excluded_attempts"]
    tags = Counter(row["tag"] for row in rows)
    assert tags == {s["tag"]: s["responses"] for s in servers if s["included"]}
    for server in servers:
        if not server["included"]:
            continue
        for key in ("before", "after"):
            state = server[key]
            assert state["ac"] and state["cpu_limit"] == 100 and state["pressure"] < 4
    totals = {}
    summary = read(path / "summary.json")
    for mode in config["modes"]:
        subset = [r for r in rows if r["mode"] == mode and (stage == "verify" or r["split"] != "dev")]
        assert all(r["slot"] == 0 and r["timings"]["cache_n"] == 0 and
                   r["timings"]["predicted_n"] == len(r["tokens"]) > 0 for r in subset)
        tokens = sum(r["timings"]["predicted_n"] for r in subset) - len(subset)
        seconds = sum(r["timings"]["predicted_ms"] for r in subset) / 1000
        tps = tokens / seconds
        assert abs(summary["scores"][mode]["tps"] - tps) < 1e-8
        assert f'pooled {mode} decode TPS {round(summary["scores"][mode]["tps"], 6)} n {len(subset)}' in log
        totals[mode] = dict(counted=tokens, seconds=seconds, tps=tps)
    result = dict(responses=n, cells=len(tags), scores=totals)
    if stage == "teacher":
        result["labels"] = teacher_labels(path, rows)
    return result


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Enable assertions to audit the study")
    checks = {step: audit(step, record) for step, record in read(ROOT / "runs.json").items()}
    print(json.dumps(checks, indent=2))
