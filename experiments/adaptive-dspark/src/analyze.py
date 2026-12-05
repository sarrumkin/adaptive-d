"""Recompute the live pilot, including block-paired uncertainty and output checks."""
from collections import Counter
import gzip
import json
from pathlib import Path
import re
import sys
import tarfile
import numpy as np
from sacrebleu.metrics import CHRF
from benchmark import FIXED, ROUTED, HEAD, kind, select

DATA = Path(__file__).resolve().parents[1] / "benchmarks"
ALL=FIXED+ROUTED

def jsonl(p):
    return [json.loads(s) for s in p.read_text().splitlines()]

def normalized(s):
    return re.findall(r"[^\W_]+",s.casefold())

def quality(rows, items):
    out={}
    for k in ("qa:en","qa:ru","translate:en","translate:ru"):
        pairs=[(r["text"].strip(),items[r["block"],k]["reference"]) for r in rows if r["kind"]==k]
        if k.startswith("qa"):
            exact=0;f1=[]
            for pred,ref in pairs:
                a,b=normalized(pred),normalized(ref)
                matches=sum((Counter(a)&Counter(b)).values())
                exact+=int(a==b);f1.append(2*matches/(len(a)+len(b)) if a or b else 1)
            out[k]=dict(exact=exact,n=len(pairs),token_f1=float(np.mean(f1)))
        else:
            metric=CHRF(word_order=2)
            result=metric.corpus_score([p for p,_ in pairs],[[r for _,r in pairs]])
            out[k]=dict(chrfpp=result.score,signature=str(metric.get_signature()),n=len(pairs))
    return out

def stats(rows):
    tokens=sum(len(r["tokens"])-1 for r in rows)
    seconds=sum(r["timings"]["predicted_ms"] for r in rows)/1000
    return dict(n=len(rows),tokens=tokens,decode_s=seconds,tps=tokens/seconds,
                mean_request_s=sum(r["seconds"] for r in rows)/len(rows),
                accepted=sum(r["accepted"] for r in rows),proposed=sum(r["proposed"] for r in rows),
                eos=sum(r["native_stop"]=="eos" for r in rows))

def check_native_logs(data, queues, rows):
    with tarfile.open(data/"server-logs.tar.gz") as logs:
        assert sum(entry.isfile() for entry in logs)==len(queues)
        for q in queues:
            b,m=q["block"],q["mode"]
            text=logs.extractfile(f"servers/{b}-{m}.log").read().decode()
            native=re.findall(r"(?<!prompt )eval time =\s+([.0-9]+) ms /\s*(\d+) tokens",text)
            assert len(native)==6, (b,m,native)
            group=[r for r in rows if r["block"]==b and r["mode"]==m]
            for (ms,n),r in zip(native[1:-1],group,strict=True):
                assert int(n)==len(r["tokens"]) and abs(float(ms)-r["timings"]["predicted_ms"])<.0051
            switches=[list(map(int,x)) for x in re.findall(r"resident_vocab from=(\d+) to=(\d+) bytes=(\d+) us=(\d+)",text)]
            assert switches==q["switches"]
            if m in ROUTED:
                active=list(map(int,re.findall(r"resident_vocab active=(\d+)",text)))
                assert active==[0]+[HEAD[r["head"]] for r in group]+[0]

def analyze(data):
    rows=jsonl(data/"rows.jsonl");queues=jsonl(data/"queues.jsonl")
    blocks=json.loads((DATA/"inputs.json").read_bytes());items={(b["block"],kind(it["text"])):it for b in blocks for it in b["items"]}
    assert len(items)==36 and len(rows)==264 and len(queues)==66
    check_native_logs(data,queues,rows)
    assert len({(q["block"],q["mode"]) for q in queues})==len(queues)
    by={(r["block"],r["kind"],r["mode"]):r for r in rows}
    assert len(by)==len(rows)
    selection=json.loads((data/"selection.json").read_bytes()); assert select([r for r in rows if r["split"]=="cal"])==selection
    hot_errors=[]; mismatches=[]
    for b in blocks:
        i=b["block"];split=b["split"]
        modes=FIXED if split=="cal" else ALL
        for mode in modes:
            actual=[r for r in rows if r["mode"]==mode and r["block"]==i]
            assert [r["kind"] for r in actual]==[kind(it["text"]) for it in b["items"]]
            for r in actual:
                k=r["kind"]; ref=by[i,k,"ar"]; item=items[i,k]; clock=r["timings"]
                assert r["split"]==split and r["source"]==item["source"] and clock["cache_n"]==0
                assert r["submitted"]==r["concurrent"]==1 and clock["prompt_n"]==len(item["ids"])
                assert clock["predicted_n"]==len(r["tokens"]) and 1<=len(r["tokens"])<=128
                assert r["native_stop"] in ("eos","limit") and (r["tokens"][-1] in r["eos_ids"])==(r["native_stop"]=="eos")
                if mode!="ar" and (r["tokens"],r["native_stop"])!=(ref["tokens"],ref["native_stop"]):
                    mismatches.append([i,k,mode])
                if mode in ROUTED:
                    head=selection["map"][k] if mode=="task" else k.split(":")[1]
                    fixed=by[i,k,head]
                    assert r["head"]==head
                    if any(r[x]!=fixed[x] for x in ("accepted","proposed","tokens","native_stop")):
                        hot_errors.append([i,k,mode,head])
    test=[r for r in rows if r["split"]=="test"];queued=[q for q in queues if q["split"]=="test"]
    sample=np.random.default_rng(20261203).integers(0,6,size=(20000,6))
    summary={};samples={}; observed={}
    for m in ALL:
        rs=[r for r in test if r["mode"]==m]; qs=sorted([q for q in queued if q["mode"]==m],key=lambda q:q["block"])
        assert [q["block"] for q in qs]==list(range(3,9))
        aggregate=stats(rs);aggregate["full_s"]=sum(q["full_s"] for q in qs)
        aggregate["mean_queue_s"]=aggregate["full_s"]/6
        aggregate["by_kind"]={k:stats([r for r in rs if r["kind"]==k]) for k in sorted(selection["map"])}
        aggregate["quality"]=quality(rs,items)
        switches=[t for q in qs for t in q["switches"]]
        assert all(t[2]==20086784 for t in switches)
        aggregate["switches"]=dict(n=len(switches),median_ms=float(np.median([t[3]/1000 for t in switches])) if switches else None,
                                   total_s=sum(t[3] for t in switches)/1e6)
        for key in ("startup_warm_s","requests_s","restore_s","shutdown_s"):
            aggregate[key]=sum(q[key] for q in qs)
        summary[m]=aggregate
        points=[]
        for q in qs:
            a=stats([r for r in rs if r["block"]==q["block"]])
            points.append([a["tokens"],a["decode_s"],q["full_s"]])
        observed[m]=np.array(points)
        samples[m]=observed[m][sample].sum(axis=1)
    contrasts={}
    for a,b in dict.fromkeys([(r,b) for r in ROUTED for b in (selection["fixed"],"mix","stock","language") if r!=b]):
        x,y=samples[a],samples[b]
        speed=(x[:,0]/x[:,1])/(y[:,0]/y[:,1]); wall=x[:,2]/y[:,2]
        contrasts[a+"/"+b]=dict(tps_ratio=summary[a]["tps"]/summary[b]["tps"],tps_ci=np.quantile(speed,[.025,.975]).tolist(),
                                wall_ratio=summary[a]["full_s"]/summary[b]["full_s"],wall_ci=np.quantile(wall,[.025,.975]).tolist(),
                                quicker_blocks=int(sum(observed[a][:,2]<observed[b][:,2])))
    # Descriptive comparisons within each domain use the same bilingual blocks.
    domains={}
    domain_contrasts={}
    for task in ("translate","qa"):
        keyed={}
        for m in ALL:
            subset=[r for r in test if r["mode"]==m and r["kind"].split(":")[0]==task]
            keyed[m]=stats(subset)
        domains[task]=keyed
        domain_contrasts[task]={}
        test_domain=[r for r in test if r["kind"].startswith(task+":")]
        def draw(mode):
            values=[]
            for block in range(3,9):
                x=stats([r for r in test_domain if r["block"]==block and r["mode"]==mode])
                values.append([x["tokens"],x["decode_s"]])
            totals=np.asarray(values)[sample].sum(axis=1)
            return totals[:,0]/totals[:,1]
        stock=draw("stock")
        for mode in ("mix","gazeta","language","task"):
            domain_contrasts[task][mode+"/stock"]={"ratio":keyed[mode]["tps"]/keyed["stock"]["tps"],
                                                  "ci":np.quantile(draw(mode)/stock,[.025,.975]).tolist()}
    vocab={m:set(ids) for m,ids in json.loads(gzip.decompress((DATA/"data/head-ids.json.gz").read_bytes())).items()}
    coverage={}
    for k in sorted(selection["map"]):
        content=[token for r in test if r["mode"]=="ar" and r["kind"]==k for token in r["tokens"][:r["content_tokens"]]]
        coverage[k]=dict(positions=len(content),covered={m:sum(t in ids for t in content) for m,ids in vocab.items()})
    return dict(coverage=coverage,domains=domains,domain_contrasts=domain_contrasts,calibration={m:stats([r for r in rows if r["split"]=="cal" and r["mode"]==m]) for m in FIXED},selection=selection,
                test=summary,contrasts=contrasts,posthoc_best_fixed=max(FIXED,key=lambda m:summary[m]["tps"]),
                mismatches=mismatches,compared_test_to_ar=len(test)-24,
                hot_mismatches=hot_errors,hot_comparisons=48)

if __name__=="__main__":
    print(json.dumps(analyze(Path(sys.argv[1]) if len(sys.argv)>1 else DATA/"data"),ensure_ascii=False,indent=2))
