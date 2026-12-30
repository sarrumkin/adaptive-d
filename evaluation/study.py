"""Run one predeclared Qwen study stage. Keep each response and audit record."""
import argparse
import json
import os
from pathlib import Path
import platform
import subprocess
import time

from tokenizers import Tokenizer

from scripts.assets import ASSETS
from src import QWEN_ARTIFACTS, QWEN_SRC

from .design import CAP, DEV, modes, read, save, schedule, select, sha, size
from .engine import (DRAFT, TARGET, WARM, complete, input_row, ready, server, status, tps,
                     verify_template)
from .traces import HEADS, ROUTED, check_trace, env_for, read_trace, vocabulary_ids


def report(**data):
    print("::orx:: " + json.dumps(data, separators=(",", ":"), allow_nan=False), flush=True)


def validate(work, config, out):
    """Reject stale assets even if widths and model dimensions happen to match."""
    assets = ASSETS["qwen"]
    models = {**assets["files"], **assets["converted"]}
    vocab = read(QWEN_ARTIFACTS / "vocabularies/manifest.json")["sha256"]
    expected = {"models/" + key: models[key]["sha256"]
                for key in [TARGET, *DRAFT.values(), "tokenizer/tokenizer.json"]}
    expected.update({"vocabularies/" + key: value for key, value in vocab.items()
                     if key != "lexicon.npz"})
    expected["inputs/panel.tsv"] = config["panel_sha256"]
    expected.update({"inputs/" + name: checksum for name, checksum in config["inputs"].items()})
    deps = {}
    for name, ref in config["dependencies"].items():
        deps[name] = work / "runs" / ref["run"] / name
        expected[str(deps[name].relative_to(work))] = ref["sha256"]
    for name in ("qrouter-policy.h", "qrouter.cpp", "qrouter.h"):
        expected["patched/src/" + name] = sha(QWEN_SRC / "router" / name)
    for name, digest in expected.items():
        if sha(work / name) != digest:
            raise ValueError(f"{name} does not match the recorded SHA-256")
    selected = read(deps["selection.json"])["selected"] if "selection.json" in deps else None
    assert config["modes"] == modes(config["stage"], selected)
    binaries = work / "metal/bin"
    identity = {f.name: sha(f) for f in sorted(binaries.iterdir()) if not f.is_symlink() and f.is_file()
                and (f.name.endswith(".dylib") or f.name == "llama-server")}
    if "llama-server" not in identity:
        raise FileNotFoundError("Build the Qwen Metal server before launching a study")
    if "binaries" in config and identity != config["binaries"]:
        raise ValueError("The engine differs from the frozen build")
    info = dict(config=config, run=out.name, revision=os.environ.get("ORX_COMMIT"),
                experiment=os.environ.get("ORX_EXPERIMENT"), hardware=subprocess.check_output(
                    ["sysctl", "-n", "machdep.cpu.brand_string"], text=True).strip(),
                macos=platform.mac_ver()[0], python=platform.python_version(), binaries=identity,
                input_hashes={k: v for k, v in expected.items() if not k.startswith("runs/")})
    save(out / "provenance.json", info)
    print("study", json.dumps({k: v for k, v in info.items() if k != "input_hashes"}))
    return deps


def cell(work, out, tok, vocab, model, stage, job, prompts, attempt, *, runtime=None):
    split, rep, block, mode = job
    tag = f"{split}-p{rep}-b{block:02d}-{mode}-a{attempt}"
    print("begin", tag, len(prompts))
    state = ready()
    if runtime is not None:
        backend_mode, actual_mode, env, events = runtime(work, out, tag, model, stage, split, mode)
    else:
        actual_mode = "teacher" if mode == "teacher-host" else mode
        audit = mode == "dspark-4" and stage == "verify"
        events = out / (tag + ".events") if audit or actual_mode in HEADS + ROUTED + ("teacher",) else None
        hidden = actual_mode == "teacher" or (split == "dev" and actual_mode == "round")
        env = env_for(work, actual_mode, events, model, states=hidden)
        if mode == "teacher-host":
            env["LLAMA_DFLASH_DEV"] = "0"
        backend_mode = actual_mode
    rows = []
    with server(work, "metal", backend_mode, out / (tag + ".log"), env) as (url, startup):
        warm_row = input_row(tok, WARM, -1)
        if split == "dev" or mode in ("ar", "teacher"):
            for prompt in [warm_row, *prompts]:
                verify_template(url, prompt)
        warm = complete(url, warm_row, 24)
        for prompt in prompts:
            response = complete(url, prompt, cap=CAP.get(split, 128))
            rows.append(dict(mode=mode, split=split, rep=rep, block=block, tag=tag, **response))
    drafts = sum(r["timings"].get("draft_n", 0) for r in rows)
    accepted = sum(r["timings"].get("draft_n_accepted", 0) for r in rows)
    meta = dict(tag=tag, before=state, after=status(), startup_s=startup, warm=warm,
                draft_n=drafts, accepted=accepted, tps=tps(rows), responses=len(rows))
    save(out / (tag + ".json"), meta)
    print("done", tag, f"decode TPS {tps(rows):.4f} accepted {accepted}/{drafts}")
    assert 0 <= accepted <= drafts
    maximum = max(r["timings"].get("draft_max_actual", 0) for r in rows)
    if mode.startswith("ngram-"):
        # A request without repeated n-grams legitimately falls back to greedy decoding.
        assert maximum <= int(mode.split("-")[2])
    else:
        expected = 0 if mode == "ar" else (int(mode.split("-")[1])
                    if mode.split("-")[0] in DRAFT else 4)
        assert maximum == expected, (mode, maximum, expected)
    if events is not None:
        ev = read_trace(events)
        check_trace(ev, actual_mode, [warm, *rows], vocab)
        print("rounds excluding warmup", int((ev["request"] > 0).sum()))
    return rows, meta


def measure(*args, runtime=None):
    for attempt in range(3):
        try:
            rows, meta = cell(*args, attempt, runtime=runtime)
            after = meta["after"]
            if not after["ac"] or after["pressure"] >= 4 or after["cpu_limit"] < 100:
                raise RuntimeError(f"Resource pause {after}")
            return rows, meta
        except (OSError, RuntimeError) as err:
            print("cell interrupted", args[-2], attempt, type(err).__name__, err)
            if attempt == 2:
                raise
            time.sleep(5)


def run(work, config, out):
    if not __debug__:
        raise RuntimeError("Run with assertions enabled to validate the measurement conditions.")
    out.mkdir(parents=True, exist_ok=False)
    stage, methods = config["stage"], config["modes"]
    save(out / "stage.json", config)
    report(phase="setup", step=0, of=1, unit="checks")
    deps = validate(work, config, out)
    vocab = vocabulary_ids(work)
    tok = Tokenizer.from_file(str(work / "models/tokenizer/tokenizer.json"))
    inputs = {Path(name).stem: read(work / "inputs" / name) for name in config["inputs"]}
    inputs["dev"] = [dict(input_row(tok, text, i), block=0) for i, text in enumerate(DEV)]
    jobs = list(schedule(stage, methods))
    assert sum(size(j[0]) for j in jobs) == config["requests"]
    report(phase="setup", step=1, of=1, unit="checks")
    model = deps.get("router.bin")
    if stage == "train":
        from training.qwen import train
        ready()
        train(deps, out, report)
        model = out / "router.bin"
    total, collected = config["requests"], []
    for job in jobs:
        split, _, block, _ = job
        prompts = [r for r in inputs[split] if r["block"] == block]
        assert [r["position"] for r in prompts] == list(range(size(split)))
        rows, meta = measure(work, out, tok, vocab, model, stage, job, prompts)
        with (out / "responses.jsonl").open("a") as stream:
            for row in rows:
                stream.write(json.dumps(row, separators=(",", ":")) + "\n")
        collected.extend(rows)
        report(phase="eval", step=len(collected), of=total, unit="requests",
               m={"tps": round(meta["tps"], 4)})
    assert len(collected) == total
    report(phase="audit", step=0, of=1, unit="checks")
    if stage == "verify":
        from .verify import verify
        result = verify(work, out, collected, inputs["dev"])
        save(out / "verification.json", result)
    if stage == "teacher":
        from training.labels import examples
        for split in ("train", "cal"):
            sample = [r for r in collected if r["split"] == split]
            save(out / f"{split}-labels.json", examples(out, split, sample))
    if stage == "calibrate":
        selection = select(collected)
        save(out / "selection.json", selection)
        print("selected", selection["selected"], "ms per round", selection["prices_ms"])
    if stage == "train":
        from training.qwen import validate_policy
        save(out / "validation.json", validate_policy(out, collected))
    scores = {}
    for mode in methods:
        group = [r for r in collected if r["mode"] == mode and (stage == "verify" or r["split"] != "dev")]
        scores[mode] = dict(tps=tps(group), n=len(group))
        print("pooled", mode, "decode TPS", round(tps(group), 6), "n", len(group))
    save(out / "summary.json", dict(completed=len(collected), planned=total, scores=scores))
    print("completed", len(collected), "of", total)
    report(phase="audit", step=1, of=1, unit="checks")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("work", type=Path)
    parser.add_argument("config", type=Path)
    parser.add_argument("--name", default=os.environ.get("ORX_RUN_ID"))
    args = parser.parse_args()
    if not args.name or Path(args.name).name != args.name or args.name in (".", ".."):
        parser.error("Provide a unique run name or run through ORX")
    work = args.work.resolve()
    run(work, read(args.config), work / "runs" / args.name)


if __name__ == "__main__":
    main()
