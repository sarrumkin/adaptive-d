"""Audit inputs, order, engine, traces, labels, calibration and live policy without model files."""
import csv
import gzip
import hashlib
from itertools import groupby
import json
import re
from zipfile import ZipFile

import numpy as np

from calibrate import candidates, select
from evidence import DATA, check_panel, check_replication, check_runs, pilot, read, rows_for, tps
from traces import EVENT, HEADS, F, D, K, buckets, check_trace, histogram

FILES = {"dspark": "Qwen3-1.7B-DSpark-Q8_0.gguf", "dflash2": "qwen3-17b-dflash2-Q8_0.gguf",
         "eagle3": "eagle3.gguf"}


def tag(r):
    return f"p{r['rep']}-b{r['block']:02d}-{r['mode']}-a{r.get('attempt', 0)}"


def events_for(key):
    path = DATA / key / "rounds.zip"
    if not path.exists():
        return {}
    with ZipFile(path) as z:
        return {name.removesuffix(".events"): np.frombuffer(z.read(name), dtype=EVENT)
                for name in z.namelist()}


def load_processes(key):
    with gzip.open(DATA / key / "servers.json.gz", "rt") as f:
        return {r["tag"]: r for r in map(json.loads, f)}


def logs_for(key):
    with gzip.open(DATA / key / "servers.log.gz", "rt") as f:
        pieces = re.split(r"^=== (.+?)\.log ===\n", f.read(), flags=re.M)
    return dict(zip(pieces[1::2], pieces[2::2]))


def accepted_per_round(events, response):
    """Successive anchor positions give nonterminal counts. The server supplies the residual."""
    timing = response["timings"]
    total = timing.get("draft_n_accepted", 0)
    if not len(events):
        assert total == 0
        return np.empty(0, dtype=np.int64)
    positions = events["pos"].astype(np.int64) - timing["prompt_n"]
    interior = np.diff(positions) - 1
    counts = np.append(interior, total - interior.sum())
    assert np.all((0 <= counts) & (counts <= K)) and counts.sum() == total
    # EOS can be the last accepted proposal. Conversely, the server may finish
    # a capped response with a single target-only step. Do not invent a bonus token.
    start = int(positions[-1]) + 1
    last = events[-1]
    emitted = response["tokens"][start:start + int(counts[-1])]
    accepted = last["ids"][last["chosen"]][:counts[-1]].tolist()
    assert emitted == accepted, (response["id"], emitted, accepted)
    return counts


def expected_jobs(stage, modes, panel):
    if stage not in ("train", "cal", "test", "replication"):
        return
    blocks, passes = {"train": (24, 1), "cal": (6, 1), "test": (12, 2),
                      "replication": (30, 2)}[stage]
    for rep in range(passes):
        for b in range(blocks):
            first = (b*26 // 6) if stage == "cal" else b % len(modes)
            ids = [(first + j) % len(modes) for j in range(len(modes))]
            for i in ids[::1 if rep == 0 else -1]:
                for r in panel:
                    if r["split"] == stage and int(r["block"]) == b:
                        yield (rep, b, modes[i], int(r["position"]), r["id"], r["family"],
                               int(r["input_tokens"]))


def command(log):
    cmd = json.loads(next(l for l in log.splitlines() if l.startswith('["$WORK/')))
    cmd[cmd.index("--port")+1] = "$PORT"
    return cmd


def check_command(log, mode, build, size):
    assert "n_slots = 1, n_ctx_slot = 2048" in log
    slots = re.findall(r"slot launch_slot_:\s+id\s+(\d+) .*processing task", log)
    assert slots == ["0"] * (size + 1), (mode, slots)
    cmd = command(log)
    assert cmd[0] == "$WORK/" + build + "/bin/llama-server"

    def val(flag):
        return cmd[cmd.index(flag)+1]
    assert val("-m") == "$WORK/models/Qwen3-1.7B-Q8_0.gguf"
    assert val("-ngl") == "99" and val("-fa") == "on"
    assert val("-np") == "1" and val("-c") == "2048"
    assert all(val(flag) == "1" for flag in ("-t", "-tb", "-td", "-tbd"))
    assert "--no-cache-prompt" in cmd and val("--cache-ram") == "0"
    if mode == "ar":
        assert "-md" not in cmd and "--spec-type" not in cmd
        return 0
    method, k = mode.split("-") if mode.split("-")[0] in FILES else ("dspark", "4")
    assert val("--spec-type") == "draft-" + method and val("-ngld") == "99"
    assert val("-md") == "$WORK/models/" + FILES[method]
    assert val("--spec-draft-n-max") == k and val("--spec-draft-p-min") == "0"
    assert "clamping to" not in log
    if mode in ("teacher", "adaptive") or mode.startswith("fixed-"):
        assert "QROUTER mode=" + mode.removeprefix("fixed-") + " backend=MTL0 K=4" in log
        assert "resident=4096,32768,151936" in log
    else:
        assert "QROUTER mode=" not in log
    return int(k)


def audit_stage(key, panel):
    rows = rows_for(key)
    cfg = read(DATA / key / "stage.json")
    stage = cfg["stage"]
    if stage == "replication":
        panel = check_replication()
    if stage in ("train", "cal", "test", "replication"):
        actual = [(r["rep"], r["block"], r["mode"], r["position"], r["id"], r["family"],
                   r["timings"]["prompt_n"]) for r in rows]
        assert actual == list(expected_jobs(stage, cfg["modes"], panel))
    if stage == "cal":
        assert cfg["modes"] == candidates()
        assert select(rows) == read(DATA / key / "selection.json")
    if stage in ("test", "replication"):
        assert cfg["modes"] == read(DATA / "cal/selection.json")["test_modes"]
        assert cfg["weights_sha256"] == read(DATA / "validation/fits.json")["weights_sha256"]
    summaries, logs = load_processes(key), logs_for(key)
    traces = events_for(key)
    shortlist = np.fromfile(DATA / "shortlist.i32", "<i4")
    assert len(set(shortlist)) == len(shortlist) == HEADS[1]
    cells, traced = set(), set()
    for name, group in groupby(rows, key=tag):
        assert name not in cells
        cells.add(name)
        part = list(group)
        mode = part[0]["mode"]
        meta = summaries[name]
        assert meta["responses"] == len(part) and abs(tps(part) - meta["tps"]) < 1e-8
        assert meta["warm"]["id"] == "dev/-1" and len(meta["warm"]["tokens"]) <= 24
        assert all(m["ac"] and m["pressure"] < 4 and m["cpu_limit"] == 100
                   for m in (meta["before"], meta["after"]))
        k = check_command(logs[name], mode, cfg["build"], len(part))
        assert meta["draft_n"] == sum(r["timings"].get("draft_n", 0) for r in part)
        assert meta["accepted"] == sum(r["timings"].get("draft_n_accepted", 0) for r in part)
        if cfg["build"] == "metal":
            assert max(r["timings"].get("draft_max_actual", 0) for r in part) == k
        if mode in ("teacher", "adaptive") or mode.startswith("fixed-") or (
                mode == "dspark-4" and stage == "verify"):
            check_trace(traces[name], mode, [meta["warm"], *part], shortlist)
            for idx, response in enumerate(part, 1):
                ev = traces[name]
                accepted_per_round(ev[ev["request"] == idx], response)
            traced.add(name)
    assert traced.issubset(traces)
    print(f"{key} verified {len(rows)} responses, {len(cells)} cells, {len(traced)} with round traces")
    return rows, traces


def verify_development(traces):
    stock = traces["p0-b00-dspark-4-a0"]
    for mode in ("fixed-151936", "teacher"):
        other = traces["p0-b00-" + mode + "-a0"]
        for key in ("pos", "anchor", "request"):
            np.testing.assert_array_equal(stock[key], other[key])
        np.testing.assert_array_equal(stock["ids"][:, 2], other["ids"][:, 2])
    report = read(DATA / "verify/validation.json")
    assert int(np.sum(stock["request"] > 0)) == report["nonwarm_rounds"]
    teacher = traces["p0-b00-teacher-a0"]
    seen = set()
    for row in report["cpu_checks"]:
        i, h = row["index"], HEADS.index(row["width"])
        seen.add((i, h))
        assert teacher["ids"][i, h].tolist() == row["metal"] == row["cpu"]
    assert len(seen) == 24 and len(seen) * 4 == report["cpu_ids"]


def verify_labels(rows, traces):
    # Reconstruct each label without importing the collector's prefix_length function.
    lookup = {(r["block"], r["position"]): r for r in rows}
    keys = []
    for name, series in sorted(traces.items()):
        block = int(name.split("-")[1][1:])
        for e in series[series["request"] > 0]:
            pos = int(e["request"]) - 1
            r = lookup[block, pos]
            assert name == tag(r)
            offset = int(e["pos"]) - r["timings"]["prompt_n"]
            continuation = r["tokens"][offset+1:offset+5]
            label = []
            for seq in e["ids"]:
                exact = np.array_equal(seq[:len(continuation)], continuation)
                length = len(continuation) if exact else int(np.argmax(seq[:len(continuation)] != continuation))
                label.append(-1 if exact and length < 4 else length)
            keys.append((block, pos, r["id"], offset, *label, int(min(label) >= 0)))
    with gzip.open(DATA / "train/labels.tsv.gz", "rt") as f:
        reader = csv.reader(f, delimiter="\t")
        next(reader)
        assert list(reader) == [list(map(str, row)) for row in keys]
    subset = [r for r in keys if r[-1]]
    data = np.load(DATA / "train/train.npz", allow_pickle=False)
    y = data["y"]
    np.testing.assert_array_equal(y, [r[4:7] for r in subset])
    np.testing.assert_array_equal(data["block"], [r[0] for r in subset])
    np.testing.assert_array_equal(data["offsets"], [[r[1], r[3]] for r in subset])
    assert data["features"].shape == (len(y), F)
    assert np.isfinite(data["mean"]).all() and (data["invsd"] > 0).all()
    counts = read(DATA / "train/reference.json")
    assert counts["rounds"] == len(keys) and counts["used"] == len(y)
    assert counts["censored"] == len(keys) - len(y)
    np.testing.assert_allclose(counts["avg_length"], y.mean(0), atol=1e-12)
    np.testing.assert_array_equal(counts["paired_difference_count"], (y[:, :2] != y[:, 2:]).sum(0))
    print("reconstructed labels", len(y), "of", len(keys))


def verify_policy(rows, traces):
    from policy import unpack, scores
    directory = DATA / "validation"
    params = unpack(directory / "router.bin")
    np.testing.assert_allclose(params[-1], read(DATA / "cal/selection.json")["cost_s"], rtol=1e-7)
    dev = read(directory / "dev.json")
    rows = [r for r in rows if r["mode"] == "adaptive"]
    path = tag(rows[0])
    ev = traces[path]
    with gzip.open(directory / (path + ".f32.gz"), "rb") as f:
        state = np.frombuffer(f.read(), "<f4").reshape(len(ev), D*K)
    band = buckets(np.fromfile(DATA / "shortlist.i32", "<i4"))
    features = []
    for i, e in enumerate(ev):
        if e["request"] == 0:
            continue
        r = int(e["request"]) - 1
        prefix = (dev[r]["tokens"] + rows[r]["tokens"])[:int(e["pos"]) + 1]
        assert prefix[-1] == e["anchor"]
        features.append(np.concatenate([state[i], histogram(prefix, band)]))
    s = scores(params, np.stack(features))
    sub = ev[ev["request"] > 0]
    np.testing.assert_allclose(s, sub["score"], rtol=2e-5, atol=1e-3)
    np.testing.assert_array_equal(s.argmax(1), sub["chosen"])
    print("replayed native router decisions", len(s))


def check_placement(manifest):
    """Non-timing diagnostic. Check the original calibration inputs and every discrete result."""
    cfg = read(DATA / "placement/stage.json")
    assert read(DATA / "placement/provenance.json")["hardware"] == "Apple M1 Pro"
    assert cfg["cal_reference"] == manifest["cal"]["run_id"]
    assert cfg["input_sha256"] == read(DATA / "cal/stage.json")["input_sha256"]
    with gzip.open(DATA / "cal/responses.jsonl.gz") as f:
        assert hashlib.file_digest(f, "sha256").hexdigest() == cfg["cal_response_sha256"]
    modes = ["ar", "dspark-3", "eagle3-1"]
    positions = [3, 5, 7, 9]
    assert cfg["positions"] == positions and cfg["modes"] == modes and cfg["verbosity"] == 4
    expected = {(r["mode"], r["position"]): r for r in rows_for("cal") if r["block"] == 0}
    rows = rows_for("placement")
    assert [(r["mode"], r["position"]) for r in rows] == [(m, i) for m in modes for i in positions]
    logs, original = logs_for("placement"), logs_for("cal")
    meta = load_processes("placement")
    scores = read(DATA / "placement/summary.json")["scores"]
    for mode, layers in zip(modes, [["29/29"], ["29/29", "5/5"], ["29/29", "2/2"]]):
        part = [r for r in rows if r["mode"] == mode]
        name = tag(part[0])
        log = logs[name]
        assert command(log) == command(original[name]) + ["--verbosity", "4"]
        k = check_command(log, mode, cfg["build"], len(part))
        assert len(re.findall(r"using device MTL0 \(Apple M1 Pro\)", log)) == len(layers)
        assert len(re.findall(r"flash_attn\s+= enabled", log)) == len(layers)
        assert re.findall(r"offloaded (\d+/\d+) layers to GPU", log) == layers
        assert meta[name]["layers"] == scores[mode]["layers"] == layers
        assert meta[name]["responses"] == scores[mode]["same"] == scores[mode]["ar"] == len(part)
        assert all(not meta[name][side]["ac"] for side in ("before", "after"))
        assert max(r["timings"].get("draft_max_actual", 0) for r in part) == k
        for r in part:
            ref, ar = (expected[m, r["position"]] for m in (mode, "ar"))
            assert tag(r) == tag(ref) == name
            assert all(r[key] == ref[key] == ar[key] for key in ("id", "family", "tokens", "stop"))
            for key in ("prompt_n", "draft_n", "draft_n_accepted", "draft_max_actual", "draft_rounds"):
                assert r["timings"].get(key) == ref["timings"].get(key)
    print("Placement verified. 12 calibration matches. Timing excluded.")


def run():
    panel = check_panel()
    manifest = check_runs()
    pilot()
    binary = None
    for key, entry in manifest.items():
        if entry["status"] != "answered":
            continue
        if key == "placement":
            check_placement(manifest)
            continue
        rows, traces = audit_stage(key, panel)
        if key == "pilot":
            continue
        info = read(DATA / key / "provenance.json")
        binary = binary or info["binaries"]
        assert binary == info["binaries"] and info["hardware"] == "Apple M1 Pro"
        if key == "verify":
            verify_development(traces)
        if key == "train":
            verify_labels(rows, traces)
        if key == "validation":
            verify_policy(rows, traces)


if __name__ == "__main__":
    run()
