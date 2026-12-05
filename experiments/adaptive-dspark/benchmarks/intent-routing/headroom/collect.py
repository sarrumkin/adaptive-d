"""Reconcile a finished ORX headroom run, then preserve its code, timers and server evidence."""
import argparse
import json
from pathlib import Path
import shutil
import sqlite3
import subprocess
import tarfile

from analyze import summarize
from freeze_a import select
from timing import analyze as timing

HERE=Path(__file__).resolve().parent


def save(path,data):
    path.write_text(json.dumps(data,ensure_ascii=False,indent=2)+"\n")


def collect(run_id,store,project_repo):
    manifest=HERE/"runs.json"
    runs=json.loads(manifest.read_bytes())
    record=next(r for r in runs if r["run_id"]==run_id)
    with sqlite3.connect((store/"orx.db").as_uri()+"?mode=ro",uri=True) as db:
        row=db.execute("""SELECT status,exit_code,experiment_id,project_id,commit_sha,command,
            datetime(ended_at/1000,'unixepoch','+3 hours') FROM runs WHERE id=?""",(run_id,)).fetchone()
    if row is None or row[:2]!=("done",0):
        raise RuntimeError(f"No successful ORX completion for {run_id}")
    assert row[2:6]==tuple(record[k] for k in ("experiment_id","project_id","commit","command"))
    raw=store/"local-runs"/run_id/"repo/evidence"
    log=store/"local-runs"/run_id/"log"
    evidence=log.read_text()
    assert "PREFLIGHT 120 prompts" in evidence and evidence.count("ACCEPT_BLOCK ")==16
    assert "PRIMARY " in evidence and "RESULT " in evidence
    data=[json.loads(line) for line in (raw/"rows.jsonl").read_text().splitlines()]
    panel=json.loads((HERE/"calibration.json").read_bytes())
    result=summarize(data,panel)
    frozen=select(raw/"rows.jsonl",panel,record)
    assert frozen==json.loads((HERE/"selection-A.json").read_bytes())
    assert frozen==select(HERE/record["pass_A_rows"],panel,record)
    assert frozen["fixed"]==result["fixed"] and frozen["heads"]==result["routes"]["selected_A"]
    recorded=json.loads((raw/"summary.json").read_bytes())
    assert all(result[k]==v for k,v in recorded.items()),"Recomputed summary differs from the ORX result"
    details=timing(raw)
    environment=json.loads((raw/"environment.json").read_bytes())
    assert environment["hardware"]=="Apple M1 Pro" and environment["cap"]==1024 and environment["ctx"]==4096
    assert environment["panels"]==json.loads((HERE/"sources.json").read_bytes())["prompt_sha256"]
    out=HERE/"data"/run_id
    out.mkdir(exist_ok=True,parents=True)
    for name in ("rows.jsonl","environment.json","summary.json"):
        shutil.copyfile(raw/name,out/name)
    shutil.copyfile(log,out/"run.log")
    with tarfile.open(out/"native-evidence.tar.gz","w:gz") as archive:
        for folder in sorted(raw.glob("*-try*")):
            archive.add(folder,arcname=folder.name)
    subprocess.run(["git","-C",str(project_repo),"archive",row[4],"--format=tar.gz","-o",
                    str(out/"runner.tar.gz")],check=True)
    save(HERE/"summary.json",result)
    save(HERE/"timing.json",details)
    rel=out.relative_to(HERE)
    record.update(status=row[0],answered=True,completed=len(data),ended_msk=row[6]+"+03:00",
                  log=str(rel/"run.log"),rows=str(rel/"rows.jsonl"),native_logs=str(rel/"native-evidence.tar.gz"),
                  runner_snapshot=str(rel/"runner.tar.gz"),summary="summary.json",timing="timing.json",
                  row_sha256=details["rows_sha256"])
    save(manifest,runs)
    return result


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("run_id")
    p.add_argument("project_repo",type=Path)
    p.add_argument("--store",type=Path,default=Path.home()/".local/share/openresearch")
    a=p.parse_args()
    summary=collect(a.run_id,a.store,a.project_repo)
    print(summary["contrasts"]["selected_A"],summary["section2_speed_gate"])
