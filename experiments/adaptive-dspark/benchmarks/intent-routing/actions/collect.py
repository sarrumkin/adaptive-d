"""Preserve an ORX action condition and verify the snapshot, panel and result it used."""
import argparse
import hashlib
import json
from pathlib import Path
import re
import shutil
import sqlite3
import subprocess

HERE = Path(__file__).resolve().parent
MODES = {"rules", "frozen", "setfit", "legacy-rules", "s1", "nli"}


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def write(path, obj):
    tmp = path.with_suffix(".partial")
    tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=2) + "\n")
    tmp.replace(path)


def collect(run_id, repo, store):
    manifest = HERE / "runs.json"
    records = json.loads(manifest.read_bytes())
    with sqlite3.connect((store / "orx.db").as_uri() + "?mode=ro", uri=True) as db:
        row = db.execute("""SELECT status, exit_code, experiment_id, project_id, commit_sha, command,
                datetime(created_at/1000,'unixepoch','+3 hours'),
                datetime(ended_at/1000,'unixepoch','+3 hours') FROM runs WHERE id=?""", (run_id,)).fetchone()
    if row is None or row[:2] != ("done", 0):
        raise RuntimeError(f"No successful ORX completion for {run_id}")
    _,_,exp,project,commit,command,created,ended = row
    known_project = records[0]["project_id"]
    assert project == known_project and command == "python3 run.py"
    base = store / "local-runs" / run_id
    src = base / "repo"
    source_mode = subprocess.check_output(["git","-C",str(repo),"show",commit+":mode.txt"],text=True).strip()
    mode = (src / "mode.txt").read_text().strip()
    assert mode == source_mode and mode in MODES
    previous = next((r for r in records if r["run_id"] == run_id), {})
    assert not previous or (previous["mode"],previous["experiment_id"],previous["commit"]) == (mode,exp,commit)
    # A failed attempt can coexist in the manifest, while one reported result answers a condition.
    assert not any(r.get("answered") and r["mode"] == mode and r["run_id"] != run_id for r in records)
    data_manifest = json.loads((HERE / "manifest.json").read_bytes())
    assert (src / "manifest.json").read_bytes() == (HERE / "manifest.json").read_bytes()
    ids = {}
    for split, expected in data_manifest["sha256"].items():
        filename = split + ".json"
        assert sha(src / filename) == expected
        if split != "train":
            for item in json.loads((src/filename).read_bytes()):
                ids[item["id"]] = dict(split=split, **{k:v for k,v in item.items() if k != "prompt"})
    evidence = src / "evidence"
    environment = json.loads((evidence / "environment.json").read_bytes())
    assert environment["mode"] == mode and environment["threads"] == 4 and environment["hardware"] == "Apple M1 Pro"
    log = (base / "log").read_text()
    configuration = [json.loads(line[7:]) for line in log.splitlines() if line.startswith("CONFIG ")]
    metrics = [json.loads(line[7:]) for line in log.splitlines() if line.startswith("RESULT ")]
    assert configuration == [environment] and metrics == [json.loads((evidence/"summary.json").read_bytes())]
    predictions = json.loads((evidence / "predictions.json").read_bytes())
    latency = json.loads((evidence / "latency.json").read_bytes())
    assert len(predictions) == len(ids) == 324 and set(ids) == {r["id"] for r in predictions}
    for r in predictions:
        assert all(r[k] == v for k,v in ids[r["id"]].items())
    assert set(latency) == {i for i in ids if ids[i]["split"] == "public"}
    assert all(len(seq)==3 and min(seq)>0 for seq in latency.values())
    artifacts = ["environment.json", "summary.json", "latency.json", "predictions.json"]
    if mode in ("setfit","frozen"):
        artifacts.append("linear.json")
        linear=json.loads((evidence/"linear.json").read_bytes())
        assert len(linear["coef"])==len(linear["classes"])==5 and all(len(w)==384 for w in linear["coef"])
    weights = None
    if mode == "setfit":
        model_path = evidence / "encoder/model.safetensors"
        weights = sha(model_path)
        assert re.findall(r"^TRAINED_ENCODER ([0-9a-f]{64})$",log,flags=re.M)==[weights]
    folder = HERE / "data" / mode
    folder.mkdir(exist_ok=True, parents=True)
    for name in artifacts:
        shutil.copyfile(evidence/name,folder/name)
    shutil.copyfile(base/"log",folder/"run.log")
    subprocess.run(["git","-C",str(repo),"archive",commit,"--format=tar.gz","-o",str(folder/"runner.tar.gz")],
                   check=True)
    entry = dict(previous,mode=mode,project_id=project,experiment_id=exp,run_id=run_id,commit=commit,
                 command=command,backend="local",created_msk=created+"+03:00",ended_msk=ended+"+03:00",
                 status="done",answered=True,completed_unique=len(predictions),planned_eval=324,
                 latency_calls=sum(map(len,latency.values())),planned_latency_calls=180,
                 log=f"data/{mode}/run.log",predictions=f"data/{mode}/predictions.json",
                 latency=f"data/{mode}/latency.json",runner=f"data/{mode}/runner.tar.gz",
                 environment=f"data/{mode}/environment.json")
    if weights:
        entry.update(trained_encoder_sha256=weights,trained_encoder_location="local-runs/"+run_id+"/repo/evidence/encoder")
    matches=[r["run_id"] for r in records]
    if run_id in matches:
        records[matches.index(run_id)] = entry
    else:
        records.append(entry)
    write(manifest,records)
    return entry


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("run_id")
    p.add_argument("project_repo",type=Path)
    p.add_argument("--store",type=Path,default=Path.home()/".local/share/openresearch")
    a=p.parse_args()
    print(json.dumps(collect(a.run_id,a.project_repo,a.store),indent=2))
