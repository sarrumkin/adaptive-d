"""Collect one finished native ORX run; query SQLite read-only and preserve the independent logs."""
import argparse
import json
from pathlib import Path
import shutil
import sqlite3
import tarfile
DATA = Path(__file__).resolve().parents[2] / "benchmarks" / "multidomain"
ROOT=DATA.parents[3]
def collect(run,stage):
    store=Path.home()/".local/share/openresearch"
    with sqlite3.connect((store/"orx.db").as_uri()+"?mode=ro",uri=True) as db:
        row=db.execute("select status,exit_code,experiment_id,project_id,commit_sha,command,datetime(created_at/1000,'unixepoch','+3 hours'),datetime(ended_at/1000,'unixepoch','+3 hours') from runs where id=?",(run,)).fetchone()
    if row is None or row[:2]!=("done",0):raise RuntimeError(f"Run {run} has not completed successfully")
    state,code,exp,project,commit,command,created,ended=row
    config=DATA/("config.json" if stage=="external" else stage+"/config.json")
    modes=json.loads(config.read_bytes())["modes"]
    folder=DATA/("data" if stage=="external" else stage)
    raw=ROOT/"tmp/multidomain-runs"/run
    for name in ("rows.jsonl","queues.jsonl","environment.json"):shutil.copyfile(raw/name,folder/name)
    shutil.copyfile(store/"run-logs"/(run+".log"),folder/"run.log")
    with tarfile.open(folder/"server-logs.tar.gz","w:gz") as a:
        for f in sorted((raw/"servers").glob("*.log")):a.add(f,arcname="servers/"+f.name)
    n=sum(1 for _ in (folder/"rows.jsonl").open());q=sum(1 for _ in (folder/"queues.jsonl").open())
    panel=DATA/("panel.json" if stage=="external" else stage+"/panel.json")
    blocks=json.loads(panel.read_bytes());expected=sum(len(b["items"]) for b in blocks)*len(modes)
    assert n==expected and q==len(blocks)*len(modes)
    rel=folder.relative_to(DATA)
    record=dict(stage=stage,project_id=project,experiment_id=exp,run_id=run,command=command,backend="local",commit=commit,
        modes=modes,planned_requests=expected,measured_requests=n,measured_queues=q,
        log=str(rel/"run.log"),rows=str(rel/"rows.jsonl"),queues=str(rel/"queues.jsonl"),native_logs=str(rel/"server-logs.tar.gz"),
        snapshot=("orx-runner.tar.gz" if stage=="external" else stage+"/orx-runner.tar.gz"),
        status=state,created_msk=created,ended_msk=ended)
    manifest=DATA/"runs.json"
    records=json.loads(manifest.read_bytes()) if manifest.exists() else []
    by_stage={r["stage"]:r for r in records};by_stage[stage]=record
    manifest.write_text(json.dumps(list(by_stage.values()),indent=2)+"\n")
    print(stage,n,q,commit)
if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("stage",choices=["calibration","external","confirmation","open-set"]);p.add_argument("run_id")
    a=p.parse_args();collect(a.run_id,a.stage)
