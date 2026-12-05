"""Reconcile each grade with the actual generated text and its individual grader receipt."""
import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import shutil
import sqlite3
import subprocess
import tarfile

HERE=Path(__file__).resolve().parent


def read(path):
    return json.loads(path.read_bytes())


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream,"sha256").hexdigest()


def verify(grades, panel, rows):
    ids={r["id"]:r["family"] for r in panel}
    for uid in ids:
        assert read(grades/("canonical-"+uid.replace("/","_")+".json"))["correct"] is True
    inputs={(r["pass"],r["mode"],r["id"]):r for r in rows}
    keys={(p,m,uid) for p in ("A","B") for m in ("ar","stock","gazeta","spanish","python") for uid in ids}
    assert len(inputs)==len(rows)==len(keys) and set(inputs)==keys
    mapping=read(grades/"mapping.json")
    assert len(mapping)==len(inputs) and {(r["pass"],r["mode"],r["id"]) for r in mapping}==keys
    cells=defaultdict(list)
    receipts={}
    for verdict in mapping:
        rep,mode,uid=verdict["pass"],verdict["mode"],verdict["id"]
        row=inputs[rep,mode,uid]
        family=ids[uid]
        assert row["family"]==verdict["family"]==family and row["native_stop"]==verdict["native_stop"]
        key=uid.replace("/","_")+"--"+hashlib.sha256(row["text"].encode()).hexdigest()
        assert key==verdict["grade"]
        if key not in receipts:
            receipts[key]=read(grades/(key+".json"))
        raw=receipts[key]
        assert isinstance(raw["correct"],bool) and raw["correct"]==verdict["correct"]
        if family=="bcb":
            assert raw["correct"]==(raw["status"]=="pass")
        else:
            assert verdict["language_correct"]==raw["language_correct"]
            assert verdict["had_box"]==(raw["extracted"] is not None)
            assert verdict["had_box"] or not verdict["correct"]
        cells["/".join([rep,mode,family])].append(verdict)
    detail={}
    for key,subset in cells.items():
        metrics=dict(n=len(subset),correct=sum(r["correct"] for r in subset),
                     stop=dict(Counter(r["native_stop"] for r in subset)))
        if subset[0]["family"]!="bcb":
            metrics.update(language_correct=sum(r["language_correct"] for r in subset),
                           no_box=sum(not r["had_box"] for r in subset))
        detail[key]=metrics
    result=dict(n=len(mapping),unique=len(receipts),by_condition=detail)
    assert read(grades/"summary.json")==result
    return result


def collect(run_id, repo, store):
    manifest=HERE/"runs.json"
    records=read(manifest)
    record,=[r for r in records if r["run_id"]==run_id]
    with sqlite3.connect((store/"orx.db").as_uri()+"?mode=ro",uri=True) as db:
        row=db.execute("""SELECT status, exit_code, project_id, experiment_id, commit_sha, command,
            datetime(ended_at/1000,'unixepoch','+3 hours') FROM runs WHERE id=?""",(run_id,)).fetchone()
    if not row or row[:2]!=("done",0):
        raise RuntimeError(f"No successful ORX completion for {run_id}")
    assert row[2:6]==tuple(record[k] for k in ("project_id","experiment_id","commit","command"))
    base=store/"local-runs"/run_id
    raw=base/"repo/evidence"
    receipt=read(raw/"input.json")
    source,=[r for r in read(HERE.parent/"runs.json") if r["run_id"]==record["generation_run"] and r.get("answered")]
    rows_path=HERE.parent/source["rows"]
    assert receipt["generation_run"]==source["run_id"] and receipt["rows_sha256"]==source["row_sha256"]==sha(rows_path)
    panel=read(HERE.parent/"calibration.json")
    grades=raw/"grades"
    result=verify(grades,panel,[json.loads(line) for line in rows_path.read_text().splitlines()])
    assert result["n"]==record["planned_generation_records"] and len(panel)==record["canonical_tasks"]
    env=read(grades/"environment.json")
    assert env["sources"]==read(HERE.parent/"sources.json")["evaluators"]
    assert env["worker_sha256"]==sha(base/"repo/quality/worker.py")
    log=(base/"log").read_text()
    reported,=[json.loads(line[7:]) for line in log.splitlines() if line.startswith("RESULT ")]
    assert reported["n"]==result["n"] and reported["unique"]==result["unique"]
    for family,key in (("bcb","python_pass_at_1"),("ru","math_ru"),("es","math_es")):
        cell=result["by_condition"]["A/ar/"+family]
        assert reported[key]==cell["correct"]/cell["n"]
    out=HERE/"data"/run_id
    out.mkdir(parents=True,exist_ok=True)
    for name in ("summary.json","mapping.json","environment.json"):
        shutil.copyfile(grades/name,out/name)
    shutil.copyfile(raw/"input.json",out/"input.json")
    shutil.copyfile(base/"log",out/"run.log")
    with tarfile.open(out/"individual-grades.tar.gz","w:gz") as archive:
        for path in sorted(grades.glob("*.json")):
            if path.name not in ("summary.json","mapping.json","environment.json"):
                archive.add(path,arcname=path.name)
    subprocess.run(["git","-C",str(repo),"archive",row[4],"--format=tar.gz","-o",str(out/"runner.tar.gz")],
                   check=True)
    rel=out.relative_to(HERE)
    record.update(status=row[0],answered=True,ended_msk=row[6]+"+03:00",completed=result["n"],
        distinct_task_answers=result["unique"],canonical_passed=len(panel),row_sha256=source["row_sha256"],
        image_id=env["image"],log=str(rel/"run.log"),summary=str(rel/"summary.json"),
        mapping=str(rel/"mapping.json"),individual_grades=str(rel/"individual-grades.tar.gz"),
        runner=str(rel/"runner.tar.gz"))
    tmp=manifest.with_suffix(".partial")
    tmp.write_text(json.dumps(records,ensure_ascii=False,indent=2)+"\n")
    tmp.replace(manifest)
    return result


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("run_id")
    p.add_argument("project_repo",type=Path)
    p.add_argument("--store",type=Path,default=Path.home()/".local/share/openresearch")
    args=p.parse_args()
    result=collect(args.run_id,args.project_repo,args.store)
    print(result["n"],result["unique"],result["by_condition"]["A/ar/bcb"])
