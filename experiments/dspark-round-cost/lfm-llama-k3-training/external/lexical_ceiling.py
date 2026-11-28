"""Measure the output vocabulary ceiling using archived greedy LFM token IDs."""
import hashlib
import json
import os
from pathlib import Path


STUDY = Path("experiments/dspark-round-cost/lfm-llama-k3-training")
OLD = Path("artifacts/lfm25-drafter-switching/2026-11-02")
OLD_RUN = "bd9edb89-823e-4499-905f-d98b5b4243b9"
SELECTION = "3259886c-43c9-4c0a-8e5d-26dce8c3ae0d"
EXPORT = "f4b7484b-6a2d-43ac-b25e-8fb5fb3d87a5"
TEST = "9d5908de-44d2-4377-ac05-b86cefaf5b8b"


def sha(data):
    return hashlib.sha256(data).hexdigest()


def checked(path, digest):
    data = path.read_bytes()
    if sha(data) != digest:
        raise ValueError(f"Changed source: {path}")
    return data


def source_rows(root, data, target_sha):
    old = root / OLD
    run = old / "heldout" / OLD_RUN
    cfg = json.loads(checked(old / "heldout-config.json", "d1b7242d66284e693d7bb7ee505210aabbac876a4a20ad1e99b5127ce9f3ee34"))
    native = json.loads((data / SELECTION / "environment.json").read_text())["config"]
    if not (cfg["target_sha256"] == native["assets"]["target"]["sha256"] == target_sha and
            cfg["repeats"] == 2 and cfg["output_cap"] == 128 and len(cfg["task_ids"]) == 16):
        raise ValueError("Target or historical held-out settings changed")
    tasks = json.loads(checked(old / "frozen-task-manifest.json", "f98d5df736da3fcc51f402d9c220978ac752ec8fea389b82835f7d767400eb89"))
    measurements = json.loads(checked(run / "measurements.json", "e1dbe4784c3b2c7b01fb7613b4954125cfb899c03b1cd985e0844a3af1ab9790"))
    target = json.loads((data / SELECTION / "environment.json").read_text())["config"]["assets"]["target"]
    if cfg["target_sha256"] != target["sha256"] or (cfg["repeats"], cfg["output_cap"]) != (2, 128):
        raise ValueError("A different AR target or workload was measured")
    tasks = {r["id"]: r for r in tasks if r["id"] in cfg["task_ids"] and r["split"] == "test"}
    if len(tasks) != 16 or sum(not t["synthetic"] for t in tasks.values()) != 4:
        raise ValueError("Historical held-out inventory changed")
    recorded = {}
    for row in measurements:
        if row["arm"] != "ar":
            continue
        key = row["task"], row["repeat"]
        response = json.loads((run / row["response"]).read_bytes())
        tokens = response["tokens"]
        token_sha = sha(json.dumps(tokens).encode())
        if (key in recorded or row["family"] != tasks[key[0]]["family"] or
                response["token_sha256"] != token_sha or row["token_sha256"] != token_sha or
                len(tokens) != 128 or row["tokens"] != 128 or row["truncated"] or
                response["final"]["truncated"] or row["stop_type"] != "limit" or
                response["final"]["stop_type"] != "limit"):
            raise ValueError(f"Invalid historical AR trace {key}")
        recorded[key] = dict(ids=tokens, sha256=token_sha, path=row["response"])
    if set(recorded) != {(t, i) for t in tasks for i in (0, 1)}:
        raise ValueError("Missing or extra AR repeats")
    result = []
    for task in cfg["task_ids"]:
        first, second = (recorded[task,i] for i in (0,1))
        repeat_equal = first["ids"] == second["ids"]
        result.append(dict(source="historical", task=task, family=tasks[task]["family"],
                           synthetic=tasks[task]["synthetic"], ids=first["ids"], repeat_equal=repeat_equal,
                           other_ids=None if repeat_equal else second["ids"],
                           source_sha256=[first["sha256"],second["sha256"]],
                           source_paths=[first["path"],second["path"]]))
    raw = checked(data / SELECTION / "test.jsonl", "b4b50a568fc04865c5bcc77080077521ce9c40af4aecc79fd78a67e6c8f05206")
    for row in map(json.loads, raw.splitlines()):
        if row["mode"] != "ar" or row["pass"] != 0:
            continue
        ids = row["tokens"]
        n = row["content_tokens"]
        if len(ids) != n + int(row["stop"] == "stop") or (row["stop"] == "stop" and ids[-1] not in (124895,124900)):
            raise ValueError("Wrong Gazeta content-token boundary")
        result.append(dict(source="gazeta", task=str(row["line"]), family="gazeta", ids=ids[:min(n,128)],
                           source_sha256=sha(json.dumps(ids).encode()), source_content_tokens=n))
    if len(result) != 24 or len({(r["source"],r["task"]) for r in result}) != 24:
        raise ValueError("Unexpected number of tasks or articles")
    for row in result:
        if not row["ids"] or any(type(t) is not int or not 0 <= t < 128000 or t in (124895,124900) for t in row["ids"]):
            raise ValueError("Invalid content IDs")
    return result


def summarize(rows, kept):
    tokens = [t for row in rows for t in row["ids"]]
    covered = sum(t in kept for t in tokens)
    metrics = dict(tasks=len(rows), positions=len(tokens), covered=covered, missing=len(tokens)-covered,
                   coverage=covered/len(tokens), windows={})
    for k in (2,3):
        scopes = {}
        for scope, minimum in (("all",2),("late",65)):
            windows = [row["ids"][i:i+k] for row in rows for i in range(1,len(row["ids"]),k) if i+1 >= minimum]
            lengths = [next((j for j,t in enumerate(w) if t not in kept),len(w)) for w in windows]
            positions = sum(map(len,windows))
            scopes[scope] = dict(windows=len(windows), positions=positions, prefix_ceiling=sum(lengths),
                                 ceiling_fraction=sum(lengths)/positions if positions else None,
                                 full_prefix_windows=sum(n==len(w) for n,w in zip(lengths,windows)))
        metrics["windows"][str(k)] = scopes
    return metrics


def run(root, out):
    data = root / STUDY / "data"
    frozen = json.loads(checked(data / TEST / "frozen-promotion.json", "2ce84944ad0c5c4b4db707436af4ba5c7406d29bc128c7980a829428ba9c459e"))
    exported = json.loads((data / EXPORT / "summary.json").read_text())
    export = exported["models"]["freq-8192"]
    if not (export["all_rows_verified"] and frozen["sha256"] == frozen["imparo_draft_sha256"] == export["sha256"]):
        raise ValueError("Selected checkpoint or validated export changed")
    ids = json.loads(checked(data / EXPORT / "freq-8192-ids.json", export["effective_ids_sha256"]))["ids"]
    kept = set(ids)
    if len(kept) != len(ids) or len(kept) != 8192:
        raise ValueError("Invalid output vocabulary")
    rows = source_rows(root, data, exported["config"]["target_sha256"])
    historical = [r for r in rows if r["source"] == "historical"]
    groups = {"historical":historical, "gazeta":[r for r in rows if r["source"] == "gazeta"],
              "public":[r for r in historical if not r["synthetic"]], "synthetic":[r for r in historical if r["synthetic"]]}
    groups.update({f"family/{f}":[r for r in historical if r["family"]==f] for f in sorted({r["family"] for r in historical})})
    report = dict(source_run=OLD_RUN, selection_run=SELECTION, export_run=EXPORT, frozen_test=TEST,
                  checkpoint_sha256=export["sha256"], effective_ids_sha256=export["effective_ids_sha256"],
                  target_sha256=exported["config"]["target_sha256"], changed_repeats=sum(not r["repeat_equal"] for r in historical),
                  groups={name:summarize(group,kept) for name,group in groups.items()})
    for row in rows:
        row["metrics"] = summarize([row],kept)
    out.mkdir(parents=True,exist_ok=True)
    (out/"references.jsonl").write_text("".join(json.dumps(r,separators=(",",":"))+"\n" for r in rows))
    (out/"summary.json").write_text(json.dumps(report,indent=2,allow_nan=False)+"\n")
    for index,row in enumerate(rows,1):
        print("::orx:: "+json.dumps(dict(phase="coverage",step=index,of=24,m=dict(missing=row["metrics"]["missing"]))),flush=True)
    print("SUMMARY",json.dumps({k:(v["covered"],v["positions"]) for k,v in report["groups"].items()}),flush=True)


if __name__ == "__main__":
    here = Path(__file__).resolve().parent
    root = Path((here / "workspace.txt").read_text().strip())
    os.nice(12)
    run(root, root / STUDY / "data" / os.environ["ORX_RUN_ID"])
