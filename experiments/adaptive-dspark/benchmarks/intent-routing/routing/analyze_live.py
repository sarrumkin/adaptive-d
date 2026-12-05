"""Recompute held-out routing contrasts from accepted paired queues and full native replies."""
import argparse
from collections import Counter, defaultdict
from pathlib import Path
import numpy as np

from calibration import read, write
from live import load_panel, verify_trace


def describe(values):
    a=np.asarray(values,dtype=float)
    if not len(a) or not np.isfinite(a).all():
        raise ValueError("Missing or invalid timing samples")
    return dict(n=len(a),p50=float(np.median(a)),p95=float(np.percentile(a,95)))


def totals(rows):
    count=sum(r["timings"]["predicted_n"]-1 for r in rows)
    seconds=sum(r["timings"]["predicted_ms"]/1000 for r in rows)
    assert seconds>0
    return [count,seconds]


def rate(t):
    return t[...,0]/t[...,1]


def contrast(candidate,control,draws):
    # Columns are decode tokens, decode seconds and full queue seconds, averaged
    # over A and B within their common block. Blocks are the resampling units.
    a=np.asarray(candidate)
    b=np.asarray(control)
    assert a.shape==b.shape==(draws.shape[1],3)
    ratio=float(rate(a.sum(axis=0))/rate(b.sum(axis=0)))
    sampled=rate(a[draws].sum(axis=1))/rate(b[draws].sum(axis=1))
    delta=a[:,2]-b[:,2]
    return dict(tps_ratio=ratio,ci95=np.quantile(sampled,[.025,.975]).tolist(),
                full_s_difference=float(delta.mean()),full_s_ci95=np.quantile(delta[draws].mean(axis=1),[.025,.975]).tolist())


def summarize_mixture(directory, mode_roles, mixture, draft):
    blocks=list(range(1,13) if mixture=="hard" else range(6))
    modes=sorted(set(mode_roles.values()))
    queues=read(directory/(mixture+"-queues.json"))
    keys={(p,b,m) for p in ("A","B") for b in blocks for m in modes}
    assert len(queues)==len(keys) and {(q["pass"],q["block"],q["mode"]) for q in queues}==keys
    blocks_by_mode=defaultdict(dict)
    subsets=defaultdict(list)
    responses={}
    switches=defaultdict(list)
    for queue in queues:
        p,b,m=queue["pass"],queue["block"],queue["mode"]
        folder=directory/queue["evidence"]
        assert not (folder.parent/"INVALID_POWER").exists()
        stored=read(folder/"queue.json")
        assert all(queue[k]==v for k,v in stored.items())
        assert queue["mixture"]==mixture and abs(sum(queue[k] for k in ("startup_s","useful_s","restore_s","shutdown_s"))-queue["full_s"])<1e-6
        rows=read(folder/"rows.json")
        panel,cap=load_panel(mixture,b)
        assert [x["id"] for x in rows]==[x["id"] for x in panel] and len(rows)==queue["n"]
        native=verify_trace((folder/"server.log").read_text(errors="replace"),queue["slots"],draft if m!="ar" else None)
        assert native==queue["changes_us"]
        switches[m].append(len(native))
        for r,it in zip(rows,panel):
            assert (r["pass"],r["block"],r["mode"],r["mixture"])==(p,b,m,mixture)
            assert r["family"]==it.get("family",it.get("cell"))
            assert r["submitted"]==r["concurrent"]==1 and len(r["tokens"])==r["timings"]["predicted_n"]
            assert r["timings"]["prompt_n"]==len(r["input_ids"]) and r["timings"]["cache_n"]==0
            assert r["native_stop"] in ("eos","limit") and (r["tokens"][-1] in r["eos_ids"])==(r["native_stop"]=="eos")
            assert r["native_stop"]=="eos" or len(r["tokens"])==cap
            assert r["client_s"]>=r["seconds"]>0
            responses[p,r["id"],m]=r
        subsets[m].extend(rows)
        blocks_by_mode[m][p,b]=totals(rows)+[queue["full_s"]]

    totals_by_mode={}
    metrics={}
    exact={}
    for m in modes:
        rows=subsets[m]
        pairs=blocks_by_mode[m]
        matrix=np.array([np.mean([pairs[p,b] for p in ("A","B")],axis=0) for b in blocks])
        totals_by_mode[m]=matrix
        families=defaultdict(list)
        mismatches=[]
        for row in rows:
            ref=responses[row["pass"],row["id"],"ar"]
            assert row["input_ids"]==ref["input_ids"]
            if row["tokens"]!=ref["tokens"] or row["native_stop"]!=ref["native_stop"]:
                mismatches.append([row["pass"],row["id"]])
            families[row["family"]].append(row)
        exact[m]=dict(pairs=len(rows),mismatches=mismatches)
        by_family={}
        for family,group in families.items():
            count,sec=totals(group)
            by_family[family]=dict(n=len(group),decode_tokens=count,decode_s=sec,tps=count/sec)
        metrics[m]=dict(tps=float(rate(matrix.sum(axis=0))),full_s_per_block=float(matrix[:,2].mean()),
            paired_block_averages=dict(zip(map(str,blocks),matrix.tolist())),by_family=by_family,
            client_s=describe([r["client_s"] for r in rows]),classifier_s=describe([r["classify_s"] for r in rows]),
            accepted=sum(r["accepted"] or 0 for r in rows),proposed=sum(r["proposed"] or 0 for r in rows),
            heads=dict(Counter(r["head"] for r in rows)),stops=dict(Counter(r["native_stop"] for r in rows)),
            switches_including_return=sum(switches[m]))
    drift=[]
    for r in subsets["ar"]:
        if r["pass"]=="A":
            other=responses["B",r["id"],"ar"]
            assert r["input_ids"]==other["input_ids"]
            if r["tokens"]!=other["tokens"] or r["native_stop"]!=other["native_stop"]:
                drift.append(r["id"])
    draws=np.random.default_rng(41205).integers(0,len(blocks),(20000,len(blocks)))
    winner=mode_roles["winner"]
    comparisons={role:contrast(totals_by_mode[winner],totals_by_mode[m],draws)
                 for role,m in mode_roles.items() if role!="winner"}
    return dict(n_queues=len(queues),n_responses=len(responses),blocks=blocks,modes=metrics,
                exact_vs_ar=exact,ar_repeat_drift=drift,winner_vs=comparisons)


def main(args):
    roles=read(args.directory/"decision.json")["roles"]
    env=read(args.directory/"environment.json")
    draft,=[path for path in env["assets"] if path.endswith("/LFM2.5-2.6B-DSpark-Q8_0.gguf")]
    results={mix:summarize_mixture(args.directory,roles,mix,draft) for mix in ("hard","old")}
    gates={role:(results["hard"]["winner_vs"][role]["tps_ratio"]>=1.03 and
                 results["hard"]["winner_vs"][role]["ci95"][0]>1) for role in ("best_fixed","incumbent")}
    gates["hard_exact"]=not results["hard"]["exact_vs_ar"][roles["winner"]]["mismatches"]
    gates["hard_success"]=all(gates.values())
    gates["old_transfer"]=results["old"]["winner_vs"]["incumbent"]["ci95"][0]>=.97
    write(args.output,dict(roles=roles,gate=gates,mixtures=results,draws=20000,seed=41205))


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("directory",type=Path)
    p.add_argument("output",type=Path)
    main(p.parse_args())
