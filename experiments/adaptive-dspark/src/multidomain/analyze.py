"""Audit every native timer, route and output; estimate paired effects across source blocks."""
from collections import Counter
import json
from pathlib import Path
import re
import tarfile
import numpy as np
from router import CANDIDATES, HEADS
from guarded import GuardedRouter, NEW_METHOD
from open_set import CapabilityRouter
DATA = Path(__file__).resolve().parents[2] / "benchmarks" / "multidomain"
def read(p):return json.loads(p.read_bytes())
def lines(p):return [json.loads(v) for v in p.read_text().splitlines()]
def rate(pair):return pair[...,0]/pair[...,1]
def compare(array, reference, draws, fn):
    centers=fn(array.sum(axis=0))/fn(reference.sum(axis=0))
    reps=fn(array[draws].sum(axis=1))/fn(reference[draws].sum(axis=1))
    return dict(ratio=float(centers),ci95=np.quantile(reps,[.025,.975]).tolist())
def study(folder,panel_path,config_path):
    blocks=read(panel_path);cfg=read(config_path);modes=cfg["modes"]; model=CapabilityRouter(library=DATA.parents[3]/"tmp/multidomain-input/langid.dylib")
    raw=lines(folder/"rows.jsonl");queues=lines(folder/"queues.jsonl")
    keys={(r["mode"],r["id"]):r for r in raw}
    cells=sorted({i["cell"] for b in blocks for i in b["items"]})
    n=sum(len(b["items"]) for b in blocks)
    assert len(raw)==len(keys)==n*len(modes) and len(queues)==len(modes)*len(blocks)
    qmap={(q["mode"],q["block"]):q for q in queues}
    decisions={};mismatch={m:[] for m in modes if m!="ar"};stats={};comparisons={}
    with tarfile.open(folder/"server-logs.tar.gz") as logs:
        assert sum(e.isfile() for e in logs)==len(queues)
        for b in blocks:
            for m in modes:
                q=qmap[m,b["block"]];items=b["items"];routed=m in CANDIDATES+("legacy",NEW_METHOD,"quoted","open")
                rows=[keys[m,i["id"]] for i in items]
                assert q["n"]==len(rows) and all(r["block"]==b["block"] for r in rows)
                trace=logs.extractfile(f"servers/{b['block']}-{m}.log").read().decode()
                native=re.findall(r"(?<!prompt )eval time =\s+([.0-9]+) ms /\s*(\d+) tokens",trace)
                assert len(native)==len(rows)+2
                if m!="ar":
                    counts=re.findall(r"\(\s*(\d+) accepted /\s*(\d+) generated\)",trace)
                    # Some one-token replies run zero draft rounds and print no acceptance line.
                    positive=[r for r in rows if r["proposed"]]
                    assert [(int(a),int(p)) for a,p in counts[1:-1]]==[(r["accepted"],r["proposed"]) for r in positive]
                active=list(map(int,re.findall(r"adaptive_head active=(\d+)",trace)))
                assert active==([0]+[HEADS[r["head"]] for r in rows]+[0] if routed else [])
                assert q["switches"]==[list(map(int,s)) for s in re.findall(r"adaptive_head from=(\d+) to=(\d+) us=(\d+)",trace)]
                assert abs(q["full_s"]-sum(q[k] for k in ("startup_s","useful_s","restore_s","shutdown_s")))<1e-6
                for item,r,(ms,num) in zip(items,rows,native[1:-1],strict=True):
                    ar=keys['ar',r['id']]
                    assert r["concurrent"]==r["submitted"]==1 and r["timings"]["cache_n"]==0 and r["prompt_length"]==ar["prompt_length"]
                    assert int(num)==len(r["tokens"])==r["timings"]["predicted_n"] and abs(float(ms)-r["timings"]["predicted_ms"])<.0051
                    assert (r["tokens"][-1] in r["eos_ids"])==(r["native_stop"]=="eos")
                    assert r["native_stop"]=="eos" or (int(num)==128 and r["native_stop"]=="limit")
                    if (r["tokens"],r["native_stop"])!=(ar["tokens"],ar["native_stop"]):mismatch[m].append(r["id"])
                    if routed:
                        assert r["head"]==model.predict(item["prompt"],m)
                        decisions.setdefault(m,Counter())[item["expected"]+"/"+r["head"]]+=1
    draws=np.random.default_rng(41204).integers(0,len(blocks),size=(20000,len(blocks)))
    has_diagnostics=any(c.startswith(("quote-","probe-")) for c in cells)
    for cell in ["all"]+(["benchmarks"] if has_diagnostics else [])+cells:
        stats[cell]={};summed={}
        for m in modes:
            vals=np.zeros((len(blocks),4))
            rs=[r for r in raw if r["mode"]==m and (cell=="all" or r["cell"]==cell or (cell=="benchmarks" and not r["cell"].startswith(("quote-","probe-"))))]
            for r in rs:
                vals[r["block"],0]+=len(r["tokens"])-1;vals[r["block"],1]+=r["timings"]["predicted_ms"]/1000
            for b in blocks:
                q=qmap[m,b["block"]]; vals[b["block"],2:]=q["full_s"],q["useful_s"]
            summed[m]=vals;v=vals.sum(axis=0)
            d=dict(n=len(rs),tps=rate(v),counted_tokens=int(v[0]),decode_s=v[1],limit=sum(r["native_stop"]=="limit" for r in rs),mean_client_s=sum(r["client_s"] for r in rs)/len(rs))
            if m!="ar":
                d["accepted"]=sum(r["accepted"] for r in rs)
                d["proposed"]=sum(r["proposed"] for r in rs)
            if cell=="all":
                queues_m=[qmap[m,b["block"]] for b in blocks]
                d.update(mean_full_s=v[2]/len(blocks),mean_useful_s=v[3]/len(blocks),
                         mean_startup_s=sum(q["startup_s"] for q in queues_m)/len(blocks),
                         mean_switch_s=sum(micros for q in queues_m for _,_,micros in q["switches"])/1e6/len(blocks))
            stats[cell][m]=d
        comparisons[cell]={}
        for m in modes:
            if m=="stock":continue
            co={"tps":compare(summed[m],summed["stock"],draws,rate)}
            if cell=="all":
                co["full_s"]=compare(summed[m],summed["stock"],draws,lambda a:a[...,2])
                co["useful_s"]=compare(summed[m],summed["stock"],draws,lambda a:a[...,3])
            comparisons[cell][m]=co
    return dict(stats=stats,over_stock=comparisons,confusion={m:dict(c) for m,c in decisions.items()},mismatches=mismatch,compared_to_ar=n*(len(modes)-1))
if __name__=="__main__":
    import sys
    stage="calibration" if "cal" in sys.argv else next((s for s in ("confirmation","open-set") if s in sys.argv),"")
    base=DATA/stage
    print(json.dumps(study(base if stage else DATA/"data",base/"panel.json",base/"config.json"),indent=2,ensure_ascii=False))
