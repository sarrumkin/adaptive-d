"""Reconcile per-request evidence with server logs and separate resident switches from cold activations."""
import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path
import re
import numpy as np

MODES = ("ar","stock","gazeta","spanish","python")
SLOTS = {"stock":0,"gazeta":1,"python":2,"spanish":3}


def describe(values):
    return dict(n=len(values),p50=float(np.median(values)),p95=float(np.percentile(values,95)),
                mean=float(np.mean(values)))


def analyze(path):
    rows=[json.loads(line) for line in (path/"rows.jsonl").read_text().splitlines()]
    indexed={(r["pass"],r["block"],r["mode"],r["id"]):r for r in rows}
    assert len(indexed)==len(rows)==480
    table=defaultdict(list)
    cold=defaultdict(list)
    returned=defaultdict(list)
    resident=defaultdict(list)
    detail=[]
    for rep in ("A","B"):
        for block in range(1,9):
            accepted=[p for p in path.glob(f"{rep}-{block}-try*") if not (p/"INVALID_POWER").exists()]
            assert len(accepted)==1,(rep,block,accepted)
            folder=accepted[0]
            for mode in MODES:
                raw=json.loads((folder/(mode+".json")).read_bytes())
                native=(folder/(mode+".log")).read_text(errors="replace")
                assert re.search(r'n_slots\s*=\s*1, n_ctx_slot\s*=\s*4096',native)
                requests=raw["rows"]
                assert all(r==indexed[rep,block,mode,r["id"]] for r in requests)
                assert len(requests)==6 and all(r["submitted"]==r["concurrent"]==1 for r in requests)
                assert all(r["timings"]["predicted_n"]==len(r["tokens"]) and r["native_stop"] in ("eos","limit")
                           for r in requests)
                actual=[list(map(int,p)) for p in re.findall(r'adaptive_head from=(\d+) to=(\d+) us=(\d+)',native)]
                assert actual==raw["changes_us"]
                has_probes=(rep=="A" and mode=="stock")
                if mode not in ("ar","stock"):
                    slot=SLOTS[mode]
                    assert [x[:2] for x in actual]==[[0,slot],[slot,0]]
                    cold[mode].append(actual[0][2])
                    returned[mode].append(actual[1][2])
                elif has_probes:
                    assert len(actual)==16
                    edges={(a,b) for a,b,_ in actual[4:]}
                    assert edges=={(a,b) for a in range(4) for b in range(4) if a!=b}
                    for a,b,us in actual[4:]:
                        resident[f"{a}->{b}"].append(us)
                else:
                    assert not actual
                decoded=sum(r["timings"]["predicted_n"]-1 for r in requests)
                seconds=sum(r["timings"]["predicted_ms"]/1000 for r in requests)
                record=dict(rep=rep,block=block,mode=mode,answers=6,decode_tokens=decoded,decode_s=seconds,
                            process_s=raw["process_s"],startup_s=raw["startup_s"],restore_s=raw["restore_s"],
                            extra_switch_probes=has_probes)
                detail.append(record)
                table[rep,mode].extend(requests)
    metrics={}
    for (rep,mode),subset in table.items():
        seconds=[r["seconds"] for r in subset]
        proposed=sum(r["proposed"] or 0 for r in subset)
        accepted=sum(r["accepted"] or 0 for r in subset)
        metrics[f"{rep}/{mode}"]=dict(response_s=describe(seconds),accepted=accepted,proposed=proposed,
                                      acceptance_rate=accepted/proposed if proposed else None,
                                      cap_stops=sum(r["native_stop"]=="limit" for r in subset))
    return dict(rows_sha256=hashlib.sha256((path/"rows.jsonl").read_bytes()).hexdigest(),
                by_block=detail,by_mode=metrics,cold_us={k:describe(v) for k,v in cold.items()},
                return_to_stock_us={k:describe(v) for k,v in returned.items()},
                resident_us={k:dict(**describe(v),blocks=v) for k,v in resident.items()})


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("evidence",type=Path)
    print(json.dumps(analyze(p.parse_args().evidence),indent=2))
