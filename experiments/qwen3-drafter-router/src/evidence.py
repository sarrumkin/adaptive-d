"""Audit portable ORX evidence with just the Python standard library."""
from collections import Counter
import csv
import gzip
import hashlib
import json
from pathlib import Path
import tarfile

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"


def read(path):
    return json.loads(path.read_bytes())


def rows_for(key):
    with gzip.open(DATA / key / "responses.jsonl.gz", "rt") as f:
        return [json.loads(line) for line in f]


def decode_steps(r):
    return len(r["tokens"]) - 1


def totals(rows):
    return sum(decode_steps(x) for x in rows), sum(x["timings"]["predicted_ms"] for x in rows) / 1000


def tps(rows):
    n, seconds = totals(rows)
    return n / seconds


def check_panel():
    with (DATA / "panel.tsv").open() as f:
        panel = list(csv.DictReader(f, delimiter="\t"))
    assert Counter(r["split"] for r in panel) == dict(train=240, cal=60, test=120)
    assert all(len({r[k] for r in panel}) == 420 for k in ("id", "prompt_sha256", "ids_sha256"))
    blocks = {(r["split"], r["block"]) for r in panel}
    groups = {(r["family"], r["group_sha256"]) for r in panel}
    assert len(blocks) == 42 and len(groups) == 168
    for part, b in blocks:
        sub = [r for r in panel if (r["split"], r["block"]) == (part, b)]
        assert [int(r["position"]) for r in sub] == list(range(10))
        assert len({(r["family"], r["group_sha256"]) for r in sub}) == 4
        assert Counter(r["family"] for r in sub) == dict(translation=3, qa=2, math=3, code=2)
    return panel


def check_runs():
    manifest = read(ROOT / "runs.json")
    for name, run in manifest.items():
        for path, digest in run["checksums"].items():
            with (ROOT / path).open("rb") as f:
                assert hashlib.file_digest(f, "sha256").hexdigest() == digest, path
        prov = read(DATA / name / "provenance.json")
        assert prov["run"] == run["run_id"] and prov["revision"] == run["commit"]
        assert prov["config"] == read(ROOT / run["config"])
        with tarfile.open(ROOT / run["source"]) as src:
            assert src.pax_headers.get("comment") == run["commit"]
            for path in ["data/panel.tsv", "data/shortlist.i32", "models.json", "data/sources.json"]:
                assert src.extractfile(path).read() == (ROOT / path).read_bytes(), path
        if run["status"] == "answered":
            summary = read(DATA / name / "summary.json")
            assert summary["completed"] == summary["planned"] and not summary["failed"]
            assert "completed" in (ROOT / run["log"]).read_text()
            rows = rows_for(name)
            assert len(rows) == summary["completed"]
            for r in rows:
                t = r["timings"]
                assert t["cache_n"] == r["slot"] == 0
                assert len(r["tokens"]) == t["predicted_n"] and 1 <= len(r["tokens"]) <= 128
                assert t["predicted_ms"] > 0 and r["stop"] in ("eos", "limit")
                assert abs(1000 * decode_steps(r) / t["predicted_ms"] - t["predicted_per_second"]) < 1e-4
        print(name, run["status"], run["run_id"])
    return manifest


def pilot():
    rows = rows_for("pilot")
    base = {r["id"]: r for r in rows if r["mode"] == "ar"}
    assert len(base) == 4
    for mode in read(DATA / "pilot/stage.json")["modes"]:
        sub = [r for r in rows if r["mode"] == mode]
        assert [r["id"] for r in sub] == list(base)
        assert all(r[k] == base[r["id"]][k] for r in sub for k in ("tokens", "stop"))
        n, sec = totals(sub)
        a = sum(r["timings"].get("draft_n_accepted", 0) for r in sub)
        d = sum(r["timings"].get("draft_n", 0) for r in sub)
        assert (a == d == 0) if mode == "ar" else (0 < a < d)
        print(f"{mode:12} {n} / {sec:.6f}s = {n/sec:.3f} TPS, accepted {a}/{d}, 4/4 match")


if __name__ == "__main__":
    check_panel()
    check_runs()
    pilot()
