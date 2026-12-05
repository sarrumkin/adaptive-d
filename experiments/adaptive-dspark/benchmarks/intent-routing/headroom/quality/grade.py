"""Grade each distinct (task, response) once and retain the mapping to every generation."""
import argparse
import collections
import hashlib
import json
from pathlib import Path
import subprocess
import duckdb

HERE = Path(__file__).resolve().parent
SOURCES = json.loads((HERE.parent/"sources.json").read_bytes())


def read_sources(folder):
    tables = {}
    for family, spec in SOURCES["parquet"].items():
        path = folder / (family + ".parquet")
        assert hashlib.sha256(path.read_bytes()).hexdigest() == spec["sha256"]
        table = duckdb.read_parquet(str(path))
        fields = ["task_id","entry_point","test","code_prompt","canonical_solution"] if family=="bcb" else ["id","answer"]
        records = table.project(", ".join(fields)).fetchall()
        tables[family] = {row[0]:dict(zip(fields[1:],row[1:])) for row in records}
    return tables


def save(path, data):
    path.write_text(json.dumps(data,ensure_ascii=False,indent=2)+"\n")


def evaluate(image, item):
    interpreter = "/usr/local/bin/python" if item["family"]=="bcb" else "/opt/math/bin/python"
    command = ["docker","run","--rm","-i","--network","none","--read-only","--cap-drop","ALL",
               "--security-opt","no-new-privileges","--pids-limit","96","--memory","2g","--cpus","1",
               "--tmpfs","/tmp:rw,nosuid,nodev,size=384m,mode=1777","--shm-size","128m",
               image,interpreter,"/opt/worker.py"]
    proc = subprocess.run(command,input=json.dumps(item),capture_output=True,text=True,timeout=320)
    results = [r[6:] for r in proc.stdout.splitlines() if r.startswith("GRADE ")]
    if proc.returncode or len(results)!=1:
        raise RuntimeError(f"Grader failed for {item['id']}: {proc.returncode} {proc.stderr[-2500:]} {proc.stdout[-250:]}")
    return json.loads(results[0])


def prepare(rows, panel, tables):
    keys = [(r["pass"],r["mode"],r["id"]) for r in rows]
    assert len(set(keys))==len(keys)
    assert all(r["id"] in panel and r["family"] == panel[r["id"]]["family"] for r in rows)
    checks, mapping = {}, []
    for r in rows:
        digest=hashlib.sha256(r["text"].encode()).hexdigest()
        uid = r["id"]
        key = uid.replace("/","_")+"--"+digest
        rec = tables[r["family"]][uid]
        task = dict(id=uid,family=r["family"],candidate=r["text"],gold=False)
        if r["family"]=="bcb":
            task.update(entry_point=rec["entry_point"],test=rec["test"])
        else:
            task["reference"]=rec["answer"]
        checks[key]=task
        mapping.append({k:r[k] for k in ("pass","mode","id","family","native_stop")} | {"grade":key})
    return checks, mapping


def load_generations(path, panel, prepare_only=False):
    if path.is_file():
        rows=[json.loads(line) for line in path.read_text().splitlines()]
        modes={"ar","stock","gazeta","spanish","python"}
        if prepare_only:
            return rows,modes
        assert len(panel)==48
    else:
        # A live held-out run stores each accepted queue with its native server log.
        decision=json.loads((path/"decision.json").read_bytes())
        modes=set(decision["roles"].values())
        assert decision["winner"] in modes and "ar" in modes and len(panel)==72
        queues=json.loads((path/"hard-queues.json").read_bytes())
        keys={(rep,block,mode) for rep in ("A","B") for block in range(1,13) for mode in modes}
        assert len(queues)==len(keys) and {(q["pass"],q["block"],q["mode"]) for q in queues}==keys
        rows=[]
        for q in queues:
            folder=path/q["evidence"]
            assert not (folder.parent/"INVALID_POWER").exists()
            group=json.loads((folder/"rows.json").read_bytes())
            assert len(group)==q["n"]==6 and q["mixture"]=="hard"
            for r in group:
                assert r["mixture"]=="hard" and all(r[k]==q[k] for k in ("pass","block","mode"))
                assert panel[r["id"]]["block"]==q["block"]
            rows.extend(group)
    assert len(rows)==len(panel)*len(modes)*2
    expected={(rep,mode,uid) for rep in ("A","B") for mode in modes for uid in panel}
    assert {(r["pass"],r["mode"],r["id"]) for r in rows}==expected
    return rows,modes


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("rows",type=Path,help="Headroom rows.jsonl or live held-out queue evidence directory")
    parser.add_argument("panel",type=Path)
    parser.add_argument("sources",type=Path)
    parser.add_argument("out",type=Path)
    parser.add_argument("--image",default="dspark-quality:41205")
    parser.add_argument("--prepare-only",action="store_true")
    args = parser.parse_args()
    panel = {r["id"]:r for r in json.loads(args.panel.read_bytes())}
    rows,unique_modes=load_generations(args.rows,panel,args.prepare_only)
    tables = read_sources(args.sources)
    checks, mapping = prepare(rows, panel, tables)
    if args.prepare_only:
        print(f"{len(mapping)} answers, {len(checks)} distinct task/text pairs")
        return
    out = args.out
    out.mkdir(parents=True,exist_ok=True)
    image = subprocess.check_output(["docker","image","inspect","--format","{{.Id}}",args.image],text=True).strip()
    receipt = dict(image=image,worker_sha256=hashlib.sha256((HERE/"worker.py").read_bytes()).hexdigest(),
                   sources=SOURCES["evaluators"])
    if (out/"environment.json").exists():
        assert receipt==json.loads((out/"environment.json").read_bytes())
    else:
        save(out/"environment.json",receipt)
    def get(key, task):
        path = out/(key+".json")
        if not path.exists():
            result = evaluate(image,task)
            staged = path.with_suffix(".partial")
            save(staged,result)
            staged.replace(path)
        return json.loads(path.read_bytes())
    # Canonical solutions and the boxed gold answers must pass in this image before
    # interpreting a model failure as task failure.
    def progress(phase, step, total, unit):
        print("::orx:: "+json.dumps(dict(phase=phase,step=step,of=total,unit=unit)),flush=True)
    progress("references",0,len(panel),"tasks")
    for index,(uid,it) in enumerate(panel.items(),1):
        rec = tables[it["family"]][uid]
        if it["family"]=="bcb":
            task = dict(candidate=rec["code_prompt"]+rec["canonical_solution"],entry_point=rec["entry_point"],
                        test=rec["test"])
        else:
            task = dict(reference=rec["answer"],candidate=r"\boxed{"+rec["answer"]+"}")
        result=get("canonical-"+uid.replace("/","_"),dict(id=uid,family=it["family"],gold=True,**task))
        if not result["correct"]:
            raise RuntimeError(f"Reference failed: {uid}, {str(result)[:800]}")
        progress("references",index,len(panel),"tasks")
    progress("answers",0,len(checks),"unique answers")
    for index,(key,task) in enumerate(checks.items(),1):
        get(key,task)
        progress("answers",index,len(checks),"unique answers")
    for r in mapping:
        result=json.loads((out/(r["grade"]+".json")).read_bytes())
        r["correct"]=result["correct"]
        if r["family"]!="bcb":
            r["language_correct"]=result["language_correct"]
            r["had_box"]=result["extracted"] is not None
    save(out/"mapping.json",mapping)
    by_condition={}
    for rep in ("A","B"):
        for mode in sorted(unique_modes):
            for family in ("bcb","ru","es"):
                subset=[r for r in mapping if (r["pass"],r["mode"],r["family"])==(rep,mode,family)]
                bucket=dict(n=len(subset),correct=sum(r["correct"] for r in subset),
                            stop=dict(collections.Counter(r["native_stop"] for r in subset)))
                if family!="bcb":
                    bucket.update(language_correct=sum(r["language_correct"] for r in subset),
                                  no_box=sum(not r["had_box"] for r in subset))
                by_condition["/".join([rep,mode,family])]=bucket
    save(out/"summary.json",dict(n=len(mapping),unique=len(checks),by_condition=by_condition))


if __name__ == "__main__":
    main()
