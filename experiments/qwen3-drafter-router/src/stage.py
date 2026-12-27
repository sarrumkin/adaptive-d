"""Execute a predeclared list of cells, recording data even when a server fails."""
import json
import os
from pathlib import Path
import platform
import subprocess
import sys
import time
import traceback

from tokenizers import Tokenizer
from engine import (DRAFT, TARGET, WARM, complete, input_row, ready, server, status, tps,
                    verify_template)
from fetch import sha
from traces import check_trace, env_for, read_trace
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DEV = (
    "Переведи на русский. Только перевод.\n\nThe orange cat is sleeping near the stove.",
    "How many pencils remain if you had 24 and gave 7 away? Show the steps.",
    "Write a Python function that adds up all the odd integers in a list. Return code only.",
    "日本語で春と秋の違いを二つ説明してください。",
)
EAGLE_HASH = "d06f66f3fa50dc104b950044b3c3705837936baa43b6077f44315df1fedcdb9d"


def save(path, data):
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n")


def validate(work, cfg, out):
    models = json.loads((ROOT / "models.json").read_bytes())
    for name in [TARGET, *DRAFT.values(), "tokenizer/tokenizer.json"]:
        actual = sha(work / "models" / name)
        expected = EAGLE_HASH if name == "eagle3.gguf" else models[name]["sha256"]
        assert actual == expected, name
    manifests = ["panel.tsv", "shortlist.i32"]
    if cfg["stage"] == "replication":
        from evidence import check_replication
        check_replication(work / "inputs")
        manifests.append("replication.tsv")
    for name in manifests:
        assert sha(work / "inputs" / name) == sha(ROOT / "data" / name), name
    binaries = work / cfg["build"] / "bin"
    identity = {f.name: sha(f) for f in sorted(binaries.iterdir()) if not f.is_symlink() and f.is_file()
                and (f.name.endswith(".dylib") or f.name == "llama-server")}
    if "binary_reference" in cfg:
        ref = json.loads((work / "runs" / cfg["binary_reference"] / "provenance.json").read_bytes())
        assert identity == ref["binaries"], "Different engine binaries"
    if "weights" in cfg:
        assert sha(work / "weights" / cfg["weights"]) == cfg["weights_sha256"]
    info = dict(config=cfg, run=out.name, revision=os.environ.get("ORX_COMMIT"),
                hardware=subprocess.check_output(["sysctl", "-n", "machdep.cpu.brand_string"],
                                                 text=True).strip(),
                macos=platform.mac_ver()[0], python=platform.python_version(), binaries=identity)
    save(out / "provenance.json", info)
    print("study", json.dumps({k: v for k, v in info.items() if k != "binaries"}))


def progress(n, total, rate):
    msg = dict(phase="eval", step=n, of=total, unit="requests", m={"tps": round(rate, 4)})
    print("::orx:: " + json.dumps(msg, separators=(",", ":")))


def cell(work, cfg, out, tok, mode, rep, block, prompts, attempt=0):
    tag = f"p{rep}-b{block:02d}-{mode}-a{attempt}"
    print("begin", tag, len(prompts))
    state = ready()
    log = out / (tag + ".log")
    extra = env_for(work, cfg, out, tag, mode)
    rows = []
    with server(work, cfg["build"], mode, log, extra) as (url, startup):
        warm_row = input_row(tok, WARM, -1)
        if cfg["stage"] in ("pilot", "verify") or mode in ("ar", "teacher"):
            for row in [warm_row] + prompts:
                verify_template(url, row)
        warm = complete(url, warm_row, 24)
        for row in prompts:
            result = complete(url, row, top_n=cfg.get("top_n", 0), tokenizer=tok)
            rows.append(dict(mode=mode, rep=rep, block=block, attempt=attempt, **result))
    drafts = sum(r["timings"].get("draft_n", 0) for r in rows)
    accepted = sum(r["timings"].get("draft_n_accepted", 0) for r in rows)
    meta = dict(tag=tag, before=state, after=status(), startup_s=startup, warm=warm,
                draft_n=drafts, accepted=accepted, tps=tps(rows), responses=len(rows))
    save(out / (tag + ".json"), meta)
    print("done", tag, f"decode TPS {tps(rows):.3f} accepted {accepted}/{drafts}")
    assert (drafts > 0) == (mode != "ar") and accepted <= drafts
    if cfg["build"] == "metal":
        actual = max(r["timings"].get("draft_max_actual", 0) for r in rows)
        expected = 0 if mode == "ar" else (int(mode.split("-")[1])
                    if mode.split("-")[0] in DRAFT else 4)
        assert actual == expected, (mode, actual, expected)
        if extra:
            ev = read_trace(extra["QROUTER_EVENTS"])
            check_trace(ev, mode, [warm, *rows], np.fromfile(work / "inputs/shortlist.i32", "<i4"))
            print("rounds excluding warmup", int((ev["request"] > 0).sum()))
    return rows, meta


def run_cell(work, cfg, out, tok, mode, rep, block, prompts):
    for attempt in range(3):
        try:
            rows, meta = cell(work, cfg, out, tok, mode, rep, block, prompts, attempt)
            after = meta["after"]
            if not after["ac"] or after["pressure"] >= 4 or after["cpu_limit"] < 100:
                raise RuntimeError(f"Resource pause {after}")
            return rows, meta
        except (OSError, RuntimeError) as err:
            print("cell interrupted", mode, rep, block, attempt, type(err).__name__, err)
            if attempt == 2:
                raise
            time.sleep(5)


def schedule(work, cfg, tok):
    if cfg["stage"] == "probe":
        records = {}
        for split, expected in cfg["input_sha256"].items():
            path = work / "inputs" / (split + ".json")
            assert sha(path) == expected
            records.update({(split, r["id"]): r for r in json.loads(path.read_bytes())})
        panel = [dict(records[r["split"], r["id"]], position=i)
                 for i, r in enumerate(cfg["cases"])]
        assert panel and len({r["id"] for r in panel}) == len(panel)
        return [(m, 0, 0, panel) for m in cfg["modes"]]
    if cfg["stage"] in ("pilot", "verify", "validate"):
        dev = [input_row(tok, text, i) for i, text in enumerate(DEV)]
        return [(m, 0, 0, dev) for m in cfg["modes"]]
    split = cfg["stage"]
    path = work / "inputs" / (split + ".json")
    assert sha(path) == cfg["input_sha256"]
    prompts = json.loads(path.read_bytes())
    modes = cfg["modes"]
    blocks, passes = {"train": (24, 1), "cal": (6, 1), "test": (12, 2),
                      "replication": (30, 2)}[split]
    assert len(prompts) == blocks * 10
    jobs = []
    for rep in range(passes):
        for b in range(blocks):
            batch = [r for r in prompts if r["block"] == b]
            assert [r["position"] for r in batch] == list(range(10))
            shift = b * len(modes) // blocks if split == "cal" else b % len(modes)
            order = modes[shift:] + modes[:shift]
            if rep == 1:
                order.reverse()
            jobs.extend((m, rep, b, batch) for m in order)
    return jobs


def main(work, config):
    cfg = json.loads(config.read_bytes())
    assert (cfg.get("top_n", 0) > 0) == (cfg["stage"] == "probe")
    rid = os.environ.get("ORX_RUN_ID") or os.environ.get("LOCAL_QWEN_STUDY_ID") or f"{cfg['stage']}-{time.time_ns()}"
    assert Path(rid).name == rid and rid not in (".", "..")
    out = work / "runs" / rid
    out.mkdir(parents=True, exist_ok=False)
    validate(work, cfg, out)
    if cfg["stage"] == "validate":
        from learn import train
        training = work / "runs" / cfg["train_reference"] / "train.npz"
        calibrate = work / "runs" / cfg["cal_reference"] / "selection.json"
        assert sha(training) == cfg["training_sha256"] and sha(calibrate) == cfg["selection_sha256"]
        train(training, json.loads(calibrate.read_bytes())["cost_s"], out)
    tok = Tokenizer.from_file(str(work / "models/tokenizer/tokenizer.json"))
    jobs = schedule(work, cfg, tok)
    if cfg["stage"] == "validate":
        save(out / "dev.json", jobs[0][-1])
    total = sum(len(job[-1]) for job in jobs)
    done, failures = 0, []
    base, scores, collected = {}, {}, []
    for mode, rep, block, prompts in jobs:
        try:
            rows, meta = run_cell(work, cfg, out, tok, mode, rep, block, prompts)
        except Exception:
            failures.append([mode, rep, block])
            traceback.print_exc()
            if cfg["stage"] in ("pilot", "verify"):
                continue
            raise
        with (out / "responses.jsonl").open("a") as f:
            for row in rows:
                f.write(json.dumps(row, separators=(",", ":")) + "\n")
        collected.extend(rows)
        if cfg["stage"] in ("pilot", "verify", "validate"):
            if mode == "ar":
                base = {r["id"]: r for r in rows}
            matches = sum(all(base.get(r["id"], {}).get(k) == r[k] for k in ("tokens", "stop"))
                          for r in rows)
            print("same tokens and stop as AR", matches, "/", len(rows))
            scores[mode] = dict(tps=tps(rows), same=matches, n=len(rows))
        done += len(rows)
        progress(done, total, meta["tps"])
    if not failures and cfg["stage"] == "verify":
        from verify import verify
        save(out / "validation.json", verify(work, out, collected))
    if not failures and cfg["stage"] == "train":
        from labels import examples
        save(out / "reference.json", examples(work, out, collected))
    if not failures and cfg["stage"] == "cal":
        from calibrate import select
        selection = select(collected)
        save(out / "selection.json", selection)
        print("selected", selection["selected"], "seconds per round", selection["cost_s"])
    if not failures and cfg["stage"] == "validate":
        from policy import validate_native
        adaptive = [r for r in collected if r["mode"] == "adaptive"]
        save(out / "validation.json", validate_native(work, out, jobs[0][-1], adaptive, out / "router.bin"))
    if not failures and "replay_sha256" in cfg:
        from target_replay import run
        run(work, cfg, out)
    for mode in cfg["modes"]:
        group = [r for r in collected if r["mode"] == mode]
        if group and mode not in scores:
            scores[mode] = dict(tps=tps(group), n=len(group))
            print("pooled", mode, "decode TPS", round(tps(group), 5), "n", len(group))
    save(out / "summary.json", dict(completed=done, planned=total, failed=failures, scores=scores))
    print("completed", done, "of", total, "failed", failures)
    if failures or done != total:
        raise RuntimeError("Incomplete matrix")


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]))
