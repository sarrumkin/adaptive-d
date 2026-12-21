"""ORX stage. Cross over six single-slot, warmed native baselines on six blocks."""
import json
import shutil
import time

from common import emit, read, sha, write
from controls import MODES, check_trace, load, native_acceptance, schedule, summarize
from native import check_assets, guard, inputs, rest, tokenize
from transport import generate, server

WARM = "List the first ten positive integers in ascending order."


def setup(root, cfg):
    binary, target, stock = check_assets(root, cfg, "dynaspec-live-build")
    models = dict(ar=None, stock=stock,
        fr32=root/"tmp/dynaspec-runs/517f33be-30fb-4743-af0a-33313e1c0909/fr32768.gguf",
        gazeta=root/"experiments/drafter-pruning/weights/LFM2.5-2.6B-DSpark-shortlist-8192.gguf",
        python=root/"tmp/open-generation-input/heads/python.gguf",
        spanish=root/"tmp/multidomain-input/heads/spanish.gguf")
    assert tuple(cfg["modes"]) == tuple(models) == MODES
    for mode, value in cfg["heads"].items():
        if sha(models[mode]) != value:
            raise ValueError(f"{mode} has different weights")
    return binary, target, models


def evaluate(root, out, cfg):
    records, done = [], 0
    rows = inputs(root, cfg, "cal")
    assert len(rows) == 110
    teacher = root/"tmp/vocab-k4"/cfg["teacher"]
    reference = {r["id"]: r for r in load(teacher/"cal.jsonl")}
    assert [r["id"] for r in rows] == list(reference)
    assert sha(teacher/"cal.jsonl") == read(teacher/"cal-audit.json")["responses_sha256"]
    binary, target, models = setup(root, cfg)
    emit("calibrate", 0, 660, "requests", disk_gib=guard(out)[0])
    for block, slot, mode in schedule():
        portion = [r for r in rows if r["block"] == block]
        assert len(portion) == (21 if block < 4 else 13)
        name = f"b{block}-{slot}-{mode}"
        log = out/(name + ".log")
        file = out/(name + ".jsonl")
        # A retry may reuse complete, validated (block, mode) cells only.
        if name in cfg.get("completed", {}):
            origin = out.parent/cfg["completed"][name]["run"]
            assert sha(origin/file.name) == cfg["completed"][name]["sha256"]
            shutil.copyfile(origin/file.name, file)
            shutil.copyfile(origin/log.name, log)
            done += len(portion)
        else:
            guard(out)
            t = time.monotonic()
            with server(binary, target, models[mode], log, depth=4, trace=True,
                        extra_args=("--load-mode", "none"),
                        extra_env={"LLAMA_DSPARK_NATIVE_D2T": "0"}) as api:
                launch_s = time.monotonic()-t
                warm = generate(api, tokenize(api, WARM), 24)
                write(out/(name + "-warm.json"), dict(launch_s=launch_s, warm=warm))
                rest(t, cfg["active_fraction"])
                with file.open("x", buffering=1) as stream:
                    for j, r in enumerate(portion):
                        if j % 4 == 0:
                            free, pressure = guard(out)
                        t = time.monotonic()
                        ids = tokenize(api, r["prompt"])
                        assert ids == reference[r["id"]]["rendered_ids"]
                        answer = generate(api, ids, r["cap"])
                        entry = dict(mode=mode, slot=slot, block=block, panel=r["panel"],
                            id=r["id"], cap=r["cap"], prompt_ids=ids, pressure=pressure,
                            unix_ns=time.time_ns(), **answer)
                        stream.write(json.dumps(entry, ensure_ascii=False)+"\n")
                        done += 1
                        if done == 1 or done % 4 == 0 or j+1 == len(portion):
                            emit("calibrate", done, 660, "requests", disk_gib=free,
                                 pressure=pressure, blocks=block)
                        rest(t, cfg["active_fraction"])
        segment = load(file)
        assert [x["id"] for x in segment] == [r["id"] for r in portion]
        assert all(x["mode"] == mode and x["block"] == block and x["slot"] == slot for x in segment)
        assert all(r["prompt_ids"] == reference[r["id"]]["rendered_ids"] for r in segment)
        visits = native_acceptance(log.read_text(errors="replace"))
        if len(visits) != len(portion)+1:
            print("TRACE WARNING", name, len(visits), len(portion)+1)
            visits = [[] for _ in range(len(portion)+1)]
        for row, trace in zip(segment, visits[1:], strict=True):
            row.update(native_cycles=trace, valid_trace=check_trace(row, trace))
        print("CELL", name, done, "valid traces", sum(r["valid_trace"] for r in segment),
              "/", len(segment), sha(file))
        records.extend(segment)
    return records, reference


def run(root, out, cfg):
    rows, reference = evaluate(root, out, cfg)
    path = out/"responses.jsonl"
    with path.open("x") as f:
        for record in rows:
            f.write(json.dumps(record, ensure_ascii=False)+"\n")
    summary = summarize(rows)
    summary.update(responses_sha256=sha(path), teacher_stock_diffs=[
        r["id"] for r in rows if r["mode"] == "stock" and any(
        r[k] != reference[r["id"]][k] for k in ("tokens", "native_stop"))])
    write(out/"summary.json", summary)
    for mode in MODES:
        m = summary["metrics"]["all"][mode]
        print("MEASURED", mode, "prompts", m["prompts"], "TPS", m["tps"],
              "cycles", m["cycles"], "ID diffs", len(m["id_diff"]),
              "stop diffs", len(m["stop_diff"]), "native traces", m["valid_trace"])
    fixed = summary["winners"]["public"]
    emit("calibrate", 660, 660, "requests", blocks=6,
         best_tps=summary["metrics"]["public"][fixed]["tps"])
    print("FINAL calibration", json.dumps(dict(
        public={m: r["tps"] for m, r in summary["metrics"]["public"].items()},
        fixed=fixed, costs=summary["cost"]["all"], sha256=sha(path))))
