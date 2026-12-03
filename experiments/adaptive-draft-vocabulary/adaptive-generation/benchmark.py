"""Measure the actual resident service and independently loaded specialist GGUFs."""
import hashlib
import json
from pathlib import Path
import random
import re
import subprocess
import time
from adaptive import HEADS, complete
from transport import server, generate, sha

MODES = ["ar", "stock", "gazeta", "python", "locked", "adaptive"]
def order(block):
    modes = MODES.copy()
    random.Random(37144).shuffle(modes)
    return modes[block % len(modes):] + modes[:block % len(modes)]

def tps(rows):
    return sum(r["timings"]["predicted_n"] - 1 for r in rows) * 1000 / sum(r["timings"]["predicted_ms"] for r in rows)

def load(path):
    return json.loads(path.read_bytes())

def report(**fields):
    print("::orx:: " + json.dumps(fields), flush=True)

def measure(root, src, dest):
    study = root / "experiments/drafter-pruning"
    target = study / "local-assets/models/LFM2.5-2.6B-Q8_0.gguf"
    stock = target.with_name("LFM2.5-2.6B-DSpark-Q8_0.gguf")
    folder = root / "tmp/adaptive-free-heads"
    binary = root / "tmp/adaptive-free-build/bin/llama-server"
    weights = {"ar": None, "stock": stock, "locked": stock, "adaptive": stock,
               "python": root / "tmp/open-generation-input/heads/python.gguf",
               "gazeta": study / "weights/LFM2.5-2.6B-DSpark-shortlist-8192.gguf"}
    heads = load(src / "heads.json")
    pins = load(src / "engine.json")
    assert sha(target) == pins["target"] and sha(stock) == pins["stock"]
    for name in heads:
        assert sha(weights[name]) == heads[name]["source_gguf_sha256"]
        assert sha(folder / f"{HEADS[name]}.bin") == heads[name]["sha256"]
    assert all(sha(binary.parent / f) == h for f, h in pins["bin"].items())
    assert sha(src / "panel.json") == pins["inputs"]
    blocks = load(src / "panel.json")
    warm = load(src / "warm.json")["ids"]
    dest.mkdir(parents=True, exist_ok=True)
    env = {"engine": pins, "hardware": subprocess.check_output(["sysctl","-n","machdep.cpu.brand_string"],text=True).strip(),
           "os": subprocess.check_output(["sw_vers"],text=True), "power_start": subprocess.check_output(["pmset","-g","batt"],text=True)}
    def record_env():
        (dest / "environment.json").write_text(json.dumps(env,indent=2)+"\n")
    record_env()
    all_rows = []
    with (dest / "rows.jsonl").open("x",buffering=1) as raw, (dest / "queues.jsonl").open("x",buffering=1) as queues:
        step = 0
        for b in blocks:
            block = b["block"]
            for mode in order(block):
                routed = mode in ("locked","adaptive")
                fixed_head = mode if mode in HEADS else "stock"
                log = dest / "servers" / f"{block}-{mode}.log"
                extra = {"LLAMA_DSPARK_NATIVE_D2T": "0"}
                if routed:
                    extra["DSPARK_ADAPTIVE_DIR"] = str(folder)
                start = time.perf_counter()
                with server(binary, target, weights[mode], log, depth=2, extra_args=("--load-mode","none"), extra_env=extra) as api:
                    generate(api, warm, 16)
                    ready = time.perf_counter()
                    subset = []
                    for item in b["items"]:
                        received = time.perf_counter()
                        row = complete(api, generate, item["prompt"], 192, None if mode=="adaptive" else fixed_head)
                        row["client_s"] = time.perf_counter() - received
                        row.update(block=block, mode=mode, id=item["id"], task=item["task"])
                        raw.write(json.dumps(row,ensure_ascii=False)+"\n")
                        subset.append(row)
                    served = time.perf_counter()
                    generate(api, warm, 4)  # default head 0 restores the stock specialist
                    restored = time.perf_counter()
                end = time.perf_counter()
                trace = log.read_text()
                if weights[mode]:
                    assert f"loading draft model '{weights[mode]}'" in trace and "n_max=2," in trace
                active = list(map(int,re.findall(r"adaptive_head active=(\d+)",trace)))
                expected = [0]+[HEADS[r["head"]] for r in subset]+[0] if routed else []
                assert active == expected,(mode,active,expected)
                switches = [list(map(int, row)) for row in re.findall(r"adaptive_head from=(\d+) to=(\d+) us=(\d+)",trace)]
                assert [v[:2] for v in switches] == [[a,b] for a,b in zip(active,active[1:]) if a!=b]
                queue = dict(block=block,mode=mode,n=len(subset),position=order(block).index(mode),
                             full_s=end-start,startup_s=ready-start,useful_s=served-ready,restore_s=restored-served,
                             shutdown_s=end-restored,switches=switches)
                queues.write(json.dumps(queue)+"\n")
                all_rows.extend(subset)
                step += 1
                values = dict(block=block,mode=mode,n=len(subset),tps=round(tps(subset),4),full_s=round(end-start,4))
                print("QUEUE "+json.dumps(values),flush=True)
                report(phase="measure",step=step,of=48,unit="queues",row="queues",m=values)
    for mode in MODES:
        rows = [r for r in all_rows if r["mode"]==mode]
        values = dict(mode=mode,n=len(rows),tps=round(tps(rows),6))
        print("RESULT "+json.dumps(values),flush=True)
        report(row="results",m=values)
    env["power_end"] = subprocess.check_output(["pmset","-g","batt"],text=True)
    record_env()
