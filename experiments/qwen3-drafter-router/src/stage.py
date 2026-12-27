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
    for name in ("panel.tsv", "shortlist.i32"):
        assert sha(work / "inputs" / name) == sha(ROOT / "data" / name), name
    binaries = work / cfg["build"] / "bin"
    identity = {f.name: sha(f) for f in sorted(binaries.iterdir()) if not f.is_symlink() and f.is_file()
                and (f.name.endswith(".dylib") or f.name == "llama-server")}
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
    extra = {}
    rows = []
    with server(work, cfg["build"], mode, log, extra) as (url, startup):
        warm_row = input_row(tok, WARM, -1)
        if cfg["stage"] == "pilot" or mode == "ar":
            for row in [warm_row] + prompts:
                verify_template(url, row)
        warm = complete(url, warm_row, 24)
        for row in prompts:
            result = complete(url, row)
            rows.append(dict(mode=mode, rep=rep, block=block, **result))
    drafts = sum(r["timings"].get("draft_n", 0) for r in rows)
    accepted = sum(r["timings"].get("draft_n_accepted", 0) for r in rows)
    meta = dict(tag=tag, before=state, after=status(), startup_s=startup, warm=warm,
                draft_n=drafts, accepted=accepted, tps=tps(rows), responses=len(rows))
    save(out / (tag + ".json"), meta)
    print("done", tag, f"decode TPS {tps(rows):.3f} accepted {accepted}/{drafts}")
    assert (drafts > 0) == (mode != "ar") and accepted <= drafts
    return rows, meta


def schedule(work, cfg, tok):
    if cfg["stage"] == "pilot":
        dev = [input_row(tok, text, i) for i, text in enumerate(DEV)]
        return [(m, 0, 0, dev) for m in cfg["modes"]]
    raise ValueError(cfg["stage"])


def main(work, config):
    cfg = json.loads(config.read_bytes())
    rid = os.environ.get("ORX_RUN_ID") or f"{cfg['stage']}-{time.time_ns()}"
    out = work / "runs" / rid
    out.mkdir(parents=True, exist_ok=False)
    validate(work, cfg, out)
    tok = Tokenizer.from_file(str(work / "models/tokenizer/tokenizer.json"))
    jobs = schedule(work, cfg, tok)
    total = sum(len(job[-1]) for job in jobs)
    done, failures = 0, []
    base, scores = {}, {}
    for mode, rep, block, prompts in jobs:
        try:
            rows, meta = cell(work, cfg, out, tok, mode, rep, block, prompts)
        except Exception:
            failures.append([mode, rep, block])
            traceback.print_exc()
            if cfg["stage"] == "pilot":
                continue
            raise
        with (out / "responses.jsonl").open("a") as f:
            for row in rows:
                f.write(json.dumps(row, separators=(",", ":")) + "\n")
        if cfg["stage"] == "pilot":
            if mode == "ar":
                base = {r["id"]: r for r in rows}
            matches = sum(all(base.get(r["id"], {}).get(k) == r[k] for k in ("tokens", "stop"))
                          for r in rows)
            print("same tokens and stop as AR", matches, "/", len(rows))
            scores[mode] = dict(tps=tps(rows), same=matches, n=len(rows))
        done += len(rows)
        progress(done, total, meta["tps"])
    save(out / "summary.json", dict(completed=done, planned=total, failed=failures, scores=scores))
    print("completed", done, "of", total, "failed", failures)
    if failures or done != total:
        raise RuntimeError("Incomplete matrix")


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]))
