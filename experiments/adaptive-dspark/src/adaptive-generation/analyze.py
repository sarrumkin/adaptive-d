"""Recompute paired throughput, end-to-end times and route fidelity from native logs."""
import hashlib
import json
from pathlib import Path
import re
import subprocess
import sys
import tarfile
import numpy as np
from adaptive import HEADS, choose_head

DATA = Path(__file__).resolve().parents[2] / "benchmarks" / "adaptive-generation"
MODES = ("ar", "stock", "gazeta", "python", "locked", "adaptive")
TASKS = ("ru", "en", "python")
def read_json(path):
    return json.loads(path.read_bytes())
def read_rows(path):
    return [json.loads(line) for line in path.read_text().splitlines()]

def verify(panel, rows, queues):
    assert [b["block"] for b in panel]==list(range(8))
    assert len(queues)==48 and len(rows)==216
    assert len({(q["mode"],q["block"]) for q in queues})==48
    with tarfile.open(DATA/"data/server-logs.tar.gz") as logs:
        assert sum(e.isfile() for e in logs)==48
        for q in queues:
            mode,b=q["mode"],q["block"]
            subset=[r for r in rows if r["mode"]==mode and r["block"]==b]
            items=panel[b]["items"]
            assert [(r["task"],r["id"]) for r in subset]==[(i["task"],i["id"]) for i in items]
            assert len(subset)==q["n"]
            assert abs(sum(q[k] for k in ("startup_s","useful_s","restore_s","shutdown_s"))-q["full_s"])<1e-6
            log=logs.extractfile(f"servers/{b}-{mode}.log").read().decode()
            native=re.findall(r"(?<!prompt )eval time =\s+([.0-9]+) ms /\s*(\d+) tokens",log)
            assert len(native)==2+len(items)
            for item,row,(ms,n) in zip(items,subset,native[1:-1],strict=True):
                t=row["timings"]
                assert row["submitted"]==row["concurrent"]==1 and t["cache_n"]==0 and row["prompt_length"]==t["prompt_n"]
                assert t["predicted_n"]==int(n)==len(row["tokens"]) and abs(t["predicted_ms"]-float(ms))<.0051
                assert (row["tokens"][-1] in row["eos_ids"])==(row["native_stop"]=="eos")
                assert row["native_stop"]=="eos" or (row["native_stop"]=="limit" and int(n)==192)
                if mode=="adaptive":
                    assert choose_head(item["prompt"])==row["head"]
            if mode!="ar":
                counts=re.findall(r"\(\s*(\d+) accepted /\s*(\d+) generated\)",log)
                assert [(int(a),int(p)) for a,p in counts[1:-1]]==[(r["accepted"],r["proposed"]) for r in subset]
            active=list(map(int,re.findall(r"adaptive_head active=(\d+)",log)))
            expected=[0]+[HEADS[r["head"]] for r in subset]+[0] if mode in ("locked","adaptive") else []
            assert active==expected
            transitions=[list(map(int,x)) for x in re.findall(r"adaptive_head from=(\d+) to=(\d+) us=(\d+)",log)]
            assert q["switches"]==transitions
            assert [(a,b) for a,b,_ in transitions]==[(a,b) for a,b in zip(expected,expected[1:]) if a!=b]

def route_diagnostics(rows, reference):
    # Compare independently timed fixed heads on the same tokens, excluding router overhead.
    counts = {task: {"matched": 0, "total": 0} for task in TASKS}
    for row in rows:
        if row["mode"] != "adaptive":
            continue
        fixed = {head: reference[head, row["task"], row["id"]] for head in HEADS}
        assert all((r["tokens"], r["native_stop"]) == (row["tokens"], row["native_stop"]) for r in fixed.values())
        times = {head: r["timings"]["predicted_ms"] for head, r in fixed.items()}
        group = counts[row["task"]]
        group["total"] += 1
        group["matched"] += times[row["head"]] == min(times.values())
    probes = [
        "Напиши функцию на Python, которая считает пустые строки.",
        "Нужна функция на Python, которая считает пустые строки.",
        "Объясни по-русски, что делает функция len в Python.",
        "Объясни по-русски, что делает def size(xs): return len(xs).",
    ]
    return {"fastest_observed_fixed_head": counts, "wording_probes": {p: choose_head(p) for p in probes}}

def analyze():
    rows=read_rows(DATA/"data/rows.jsonl"); qs=read_rows(DATA/"data/queues.jsonl")
    panel=read_json(DATA/"inputs.json")
    verify(panel,rows,qs)
    reference={(r["mode"],r["task"],r["id"]):r for r in rows}
    assert len(reference)==len(rows)
    exact=[]; fidelity=[]; decisions={t:{} for t in TASKS}
    for r in rows:
        mode,task,key=r["mode"],r["task"],r["id"]
        ref=reference["ar",task,key]
        assert ref["prompt_length"]==r["prompt_length"]
        if mode!="ar" and (ref["tokens"],ref["native_stop"])!=(r["tokens"],r["native_stop"]):
            exact.append([mode,task,key])
        if mode in ("adaptive","locked"):
            fixed=reference[r["head"],task,key]
            if (r["proposed"],r["accepted"])!=(fixed["proposed"],fixed["accepted"]):
                fidelity.append([mode,task,key])
        if mode=="adaptive":
            d=decisions[task]; d[r["head"]]=1+d.get(r["head"],0)
    rng=np.random.default_rng(37144)
    sizes={b["block"]:len(b["items"]) for b in panel}
    stats={};contrasts={}
    for group in ("all","ru","en","python","queue3","queue6"):
        bids=np.array([b for b,n in sizes.items() if not group.startswith("queue") or int(group[-1])==n])
        strata=[bids[[sizes[b]==n for b in bids]] for n in (3,6)]
        draws=np.concatenate([rng.choice(s,(20000,len(s)),replace=True) for s in strata if len(s)],axis=1)
        means={}; sampled={};stats[group]={}
        for m in MODES:
            values=np.zeros((8,5))
            selected=[r for r in rows if r["block"] in bids and r["mode"]==m and (group not in TASKS or r["task"]==group)]
            for r in selected:
                v=values[r["block"]]
                v[0]+=r["timings"]["predicted_n"]-1;v[1]+=r["timings"]["predicted_ms"]/1000
                v[4]+=r["client_s"]
            for q in qs:
                if q["block"] in bids and q["mode"]==m:
                    values[q["block"],2:4]=q["full_s"],q["useful_s"]
            sums=values[bids].sum(axis=0)
            means[m]=sums
            sampled[m]=values[draws].sum(axis=1)
            item=dict(n=len(selected),tokens=int(sums[0]),decode_s=sums[1],tps=sums[0]/sums[1],
                      mean_response_s=sums[4]/len(selected),eos=sum(r["native_stop"]=="eos" for r in selected),
                      accepted=sum(r["accepted"] for r in selected),proposed=sum(r["proposed"] for r in selected))
            if group not in TASKS: item.update(mean_full_s=sums[2]/len(bids),mean_useful_s=sums[3]/len(bids))
            stats[group][m]=item
        contrasts[group]={}
        for baseline in ("stock","locked","gazeta","python","ar"):
            metrics={"tps":lambda x:x[...,0]/x[...,1]}
            if group not in TASKS:
                metrics.update(full_s=lambda x:x[...,2],useful_s=lambda x:x[...,3])
            result={}
            for name,fn in metrics.items():
                ratio=fn(means["adaptive"])/fn(means[baseline])
                boot=fn(sampled["adaptive"])/fn(sampled[baseline])
                result[name]=dict(ratio=ratio,ci95=np.quantile(boot,[.025,.975]).tolist())
            contrasts[group][baseline]=result
    initial=[]; repeat=[]
    for q in qs:
        if q["mode"]!="adaptive":continue
        loaded={0}
        for _,b,us in q["switches"]:
            (repeat if b in loaded else initial).append(us)
            loaded.add(b)
    prior=read_json(DATA.parent/"free-generation/summary.json")["stats"]
    calibration={m:sum(t[m]["counted_tokens"] for t in prior.values())/sum(t[m]["decode_s"] for t in prior.values()) for m in prior["ru"]}
    assert max(calibration,key=calibration.get)=="stock"
    return dict(route_diagnostics=route_diagnostics(rows,reference),stats=stats,adaptive_over=contrasts,calibration=calibration,head_choices=decisions,exact_mismatches=exact,
                ar_pairs=180,adaptive_vs_fixed_count_mismatches=fidelity,draft_count_pairs=72,
                first_switch_us=initial,resident_switch_us=repeat)

def grading():
    panel=read_json(DATA/"inputs.json")
    cases={i["id"]:i["cases"] for b in panel for i in b["items"] if i["task"]=="python"}
    worker=Path(__file__).resolve().parents[1] / "free-generation/check_functions.py"
    unique={};language={}
    for r in read_rows(DATA/"data/rows.jsonl"):
        if r["task"]!="python":
            if r["mode"]=="adaptive":
                cyr=len(re.findall("[а-яё]",r["text"].lower()));lat=len(re.findall("[a-z]",r["text"].lower()))
                language[r["task"]+"/"+r["id"]]=dict(cyrillic=cyr,latin=lat)
            continue
        key=r["id"]+"/"+hashlib.sha256(r["text"].encode()).hexdigest()
        if key not in unique:
            payload=dict(id=r["id"],text=r["text"],cases=cases[r["id"]])
            proc=subprocess.run([sys.executable,"-I","-S",str(worker),"one"],input=json.dumps(payload),
                                text=True,capture_output=True,timeout=5,check=True)
            unique[key]=dict(result=json.loads(proc.stdout),modes=[])
        unique[key]["modes"].append(r["mode"])
    return dict(code=unique,scripts=language)

if __name__=="__main__":
    print(json.dumps(grading() if "grade" in sys.argv else analyze(),indent=2,ensure_ascii=False))
