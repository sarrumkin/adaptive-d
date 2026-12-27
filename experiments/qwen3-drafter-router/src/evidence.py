"""Audit portable ORX evidence with just the Python standard library."""
from collections import Counter
import csv
import gzip
import hashlib
import json
import math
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


def check_panel(directory=DATA):
    with (directory / "panel.tsv").open() as f:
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


def check_replication(directory=DATA):
    original = check_panel(directory)
    with (directory / "replication.tsv").open() as f:
        rows = list(csv.DictReader(f, delimiter="\t"))
    assert len(rows) == 300 and {r["split"] for r in rows} == {"replication"}
    for field in ("id", "prompt_sha256", "ids_sha256"):
        assert len({r[field] for r in original + rows}) == 720
    def groups(seq):
        return {(r["family"], r["group_sha256"]) for r in seq}
    assert groups(original).isdisjoint(groups(rows))
    assert Counter(f for f, _ in groups(rows)) == dict(translation=30, qa=6, math=30, code=30)
    assert len({r["context_sha256"] for r in rows if r["family"] == "qa"} - {"-"}) == 60
    for b in range(30):
        sub = [r for r in rows if int(r["block"]) == b]
        assert [int(r["position"]) for r in sub] == list(range(10))
        assert {int(r["cluster"]) for r in sub} == {(b % 6 + b // 6) % 6}
        assert len(groups(sub)) == 4
        assert Counter(r["family"] for r in sub) == dict(translation=3, qa=2, math=3, code=2)
    for c in range(6):
        sub = [r for r in rows if int(r["cluster"]) == c]
        assert len(sub) == 50 and len(groups(sub)) == 16
        assert len({r["group_sha256"] for r in sub if r["family"] == "qa"}) == 1
        assert len({int(r["block"]) % 6 for r in sub}) == 5
    return rows


def check_runs():
    manifest = read(ROOT / "runs.json")
    assert len({r["run_id"] for r in manifest.values()}) == len(manifest)
    for name, run in manifest.items():
        for path, digest in run["checksums"].items():
            with (ROOT / path).open("rb") as f:
                assert hashlib.file_digest(f, "sha256").hexdigest() == digest, path
        prov = read(DATA / name / "provenance.json")
        assert prov["run"] == run["run_id"] and prov["revision"] == run["commit"]
        assert prov["config"] == read(ROOT / run["config"])
        with tarfile.open(ROOT / run["source"]) as src:
            assert src.pax_headers.get("comment") == run["commit"]
            assert src.extractfile("stage.json").read() == (ROOT / run["config"]).read_bytes()
            paths = ["data/panel.tsv", "data/shortlist.i32", "models.json", "data/sources.json"]
            if prov["config"]["stage"] == "replication":
                paths.extend(["data/replication.tsv", "replication/protocol.md"])
            if prov["config"]["stage"] == "placement":
                paths.append("diagnosis/protocol.md")
            if "replay_sha256" in prov["config"]:
                paths.extend(["data/replication.tsv", "data/replay.json", "replication/diagnostic.md",
                              "engine/replay.cpp"])
            for path in paths:
                assert src.extractfile(path).read() == (ROOT / path).read_bytes(), path
        cfg = prov["config"]
        if "binary_reference" in cfg:
            assert cfg["binary_reference"] == manifest["verify"]["run_id"]
            assert prov["binaries"] == read(DATA / "verify/provenance.json")["binaries"]
        if cfg["stage"] == "validate":
            assert cfg["train_reference"] == manifest["train"]["run_id"]
            assert cfg["cal_reference"] == manifest["cal"]["run_id"]
            assert cfg["training_sha256"] == manifest["train"]["checksums"]["data/train/train.npz"]
            assert cfg["selection_sha256"] == manifest["cal"]["checksums"]["data/cal/selection.json"]
        if cfg["stage"] in ("test", "replication"):
            assert cfg["weights_sha256"] == manifest["validation"]["checksums"]["data/validation/router.bin"]
            assert cfg["modes"] == read(DATA / "cal/selection.json")["test_modes"]
        if cfg["stage"] == "replication":
            base = read(DATA / "test/stage.json")
            assert cfg == dict(base, stage="replication", input_sha256=cfg["input_sha256"])
        if run["status"] == "answered":
            summary = read(DATA / name / "summary.json")
            assert summary["completed"] == summary["planned"] and not summary["failed"]
            assert "completed" in (ROOT / run["log"]).read_text()
            rows = rows_for(name)
            assert len(rows) == summary["completed"]
            assert set(cfg["modes"]) == set(summary["scores"]) == {r["mode"] for r in rows}
            for mode in cfg["modes"]:
                subset = [r for r in rows if r["mode"] == mode]
                score = summary["scores"][mode]
                assert len(subset) == score["n"] and math.isclose(tps(subset), score["tps"], rel_tol=1e-12)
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


def held_out(panel, split="test"):
    """Rebuild the six rates directly in pure Python, independently of the inference script."""
    measurements = rows_for(split)
    modes = read(DATA / split / "stage.json")["modes"]
    expected = {(p, r["id"]) for p in (0, 1) for r in panel if r["split"] == split}
    size = {"test": 240, "replication": 600}[split]
    assert modes[0] == "ar" and len(modes) == 6 and len(measurements) == 6*size and len(expected) == size
    print(split, "counts refer to token IDs after the first token of each response.")
    for mode in modes:
        cases = {(r["rep"], r["id"]): r for r in measurements if r["mode"] == mode}
        assert set(cases) == expected
        if mode == "ar":
            reference = cases
        ids = sum(r["tokens"] != reference[k]["tokens"] for k, r in cases.items())
        stops = sum(r["stop"] != reference[k]["stop"] for k, r in cases.items())
        steps = sum(len(r["tokens"]) for r in cases.values()) - len(cases)
        seconds = math.fsum(r["timings"]["predicted_ms"] for r in cases.values()) / 1000
        print(f"{mode:16} {steps} / {seconds:.6f}s = {steps/seconds:.3f} TPS, "
              f"different IDs {ids}/{size}, different stops {stops}/{size}")


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("Enable Python assertions for the validation checks.")
    panel = check_panel()
    manifest = check_runs()
    pilot()
    if "test" in manifest and manifest["test"]["status"] == "answered":
        held_out(panel)
    if "replication" in manifest and manifest["replication"]["status"] == "answered":
        held_out(check_replication(), "replication")
