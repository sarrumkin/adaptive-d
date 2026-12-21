"""Collect an aligned stock-teacher trace in serial. The closed template only appends two IDs."""
import json
import shutil
import struct
import sys
import time

from common import STUDY, emit, read, sha, write
from native import check_assets, guard, inputs, rest, tokenize
from transport import generate, server

HEADER = struct.pack("<8sII", b"DYTRACE1", 2048, 16)
ROW_SIZE = (2048+18)*4


def size(path):
    n, m = divmod(path.stat().st_size-len(HEADER), ROW_SIZE)
    assert m == 0 and n % 4 == 0 and n >= 0
    return n


def queue(root, cfg, key):
    direct = key.startswith("direct_")
    split = key.removeprefix("direct_")
    rows = inputs(root, cfg, split)
    if split == "train" or direct:
        rows = [r for r in rows if r["panel"] != "chat"]
    return rows, direct


def completed(cfg, out, key, rows, path, responses):
    """Reuse only a complete, explicitly pinned prefix if a run was interrupted."""
    if key not in cfg.get("resume", {}):
        return 0, 0
    spec = cfg["resume"][key]
    source = out.parent/spec["run"]
    old = source/responses.name
    assert sha(old) == spec["journal"]
    prefix = [json.loads(line) for line in old.read_bytes().splitlines()[:spec["count"]]]
    assert len(prefix) == spec["count"] > 0
    assert [r["id"] for r in prefix] == [r["id"] for r in rows[:len(prefix)]]
    assert all(r["cap"] == q["cap"] for r, q in zip(prefix, rows))
    end = prefix[-1]["trace_end"]
    with (source/path.name).open("rb") as stream, path.open("xb") as f:
        left = len(HEADER)+end*ROW_SIZE
        while left:
            buf = stream.read(min(left, 1 << 20))
            if not buf:
                raise ValueError("Incomplete prefix")
            f.write(buf)
            left -= len(buf)
    assert sha(path) == spec["trace_prefix"] and size(path) == end
    with responses.open("x") as f:
        for record in prefix:
            f.write(json.dumps(record, ensure_ascii=False)+"\n")
    return len(prefix), end


def collect(root, out, cfg, key, models):
    from audit_alignment import audit
    binary, target, stock = models
    rows, direct = queue(root, cfg, key)
    prompts = out/(key+"-prompts.jsonl")
    prompts.write_text("".join(json.dumps(r, ensure_ascii=False)+"\n" for r in rows))
    path, responses = out/(key+".trace"), out/(key+".jsonl")
    start, offset = completed(cfg, out, key, rows, path, responses)
    part = out/(key+".segment") if start else path
    env = {"DYNASPEC_TRACE": str(part), "DYNASPEC_TOPL": "16"}
    free, pressure = guard(out)
    emit(key, start, len(rows), "prompts", disk_gib=free)
    active = idle = 0.
    if start < len(rows):
        with server(binary, target, stock, out/(key+".log"), depth=4,
                    extra_args=("--load-mode", "none", "--no-spec-draft-backend-sampling"),
                    extra_env=env) as api, responses.open("a" if start else "x", buffering=1) as f:
            with part.open("rb") as g:
                assert g.read(len(HEADER)) == HEADER
            assert size(part) == 0
            for i, r in enumerate(rows[start:], start+1):
                if (i-1-start) % 4 == 0:
                    free, pressure = guard(out)
                started = time.monotonic()
                ids = tokenize(api, r["prompt"])
                assert ids[-1] == 124901
                if direct:
                    ids = ids + [124902, 8]
                assert len(ids)+r["cap"]+5 < 2048
                begin = size(part)
                answer = generate(api, ids, r["cap"])
                end = size(part)
                rec = dict(id=r["id"], panel=r["panel"], block=r["block"], cap=r["cap"],
                           rendered_ids=ids, trace_start=offset+begin, trace_end=offset+end, **answer)
                f.write(json.dumps(rec, ensure_ascii=False)+"\n")
                if i <= 2 or i % 4 == 0 or i == len(rows):
                    emit(key, i, len(rows), "prompts", anchors=(offset+end)//4,
                         disk_gib=free, pressure=pressure)
                a, b = rest(started, cfg["active_fraction"])
                active += a
                idle += b
        if start:
            with part.open("rb") as g, path.open("ab") as f:
                assert g.read(len(HEADER)) == HEADER
                shutil.copyfileobj(g, f)
    metrics = audit(prompts, responses, path)
    assert metrics["verified_anchors"] > 0
    metrics.update(active_s=active, idle_s=idle, resumed=start, direct=direct)
    write(out/(key+"-audit.json"), metrics)
    print("ALIGNED", key, json.dumps(metrics))
    return metrics


def run(root, out, cfg):
    sys.path.insert(0, str((root/STUDY).parents[2]/"dynaspec/training"))
    models = check_assets(root, cfg)
    if "decision" in cfg:
        assert sha(out.parent/cfg["selection"]/"decision.json") == cfg["decision"]
    result = {key: collect(root, out, cfg, key, models) for key in cfg["splits"]}
    write(out/"summary.json", result)
    print("FINAL teacher", json.dumps(result))
