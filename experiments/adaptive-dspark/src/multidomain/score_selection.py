"""Choose the policy and fixed baseline solely from native calibration measurements."""
import json
from pathlib import Path
from router import CANDIDATES, HEADS, Router
DATA = Path(__file__).resolve().parents[2] / "benchmarks" / "multidomain"

def select(folder):
    panel=[r for b in json.loads((DATA/"calibration/panel.json").read_bytes()) for r in b["items"]]
    records=[json.loads(line) for line in (folder/"rows.jsonl").read_text().splitlines()]
    assert len(records)==180
    keyed={(r["mode"],r["id"]):r for r in records}
    model=Router()
    def rate(rows):return sum(r["timings"]["predicted_n"]-1 for r in rows)*1000/sum(r["timings"]["predicted_ms"] for r in rows)
    stats={}
    for policy in ("legacy",)+CANDIDATES:
        chosen=[model.predict(r["prompt"],policy) for r in panel]
        rows=[keyed[h,r["id"]] for h,r in zip(chosen,panel)]
        correct={h:sum(r["expected"]==h and a==h for a,r in zip(chosen,panel)) for h in HEADS}
        wrong=18-correct["stock"]
        matched=sum(correct.values());worst=min(correct[h] for h in HEADS if h!="stock")
        stats[policy]=dict(replay_tps=rate(rows),matched=matched,specialist_on_unsupported=wrong,correct=correct,
                           eligible=wrong==0 and worst>=3,worst=worst)
    eligible=[c for c in CANDIDATES if stats[c]["eligible"]]
    winner=max(eligible,key=lambda c:stats[c]["replay_tps"]) if eligible else max(CANDIDATES,key=lambda c:(-stats[c]["specialist_on_unsupported"],stats[c]["worst"],stats[c]["replay_tps"]))
    fixed={h:rate([r for r in records if r["mode"]==h]) for h in ("ar",*HEADS)}
    return dict(selected=winner,fixed_selected=max(fixed,key=fixed.get),fixed_tps=fixed,candidates=stats)
if __name__=="__main__":
    import sys
    print(json.dumps(select(Path(sys.argv[1]) if len(sys.argv)>1 else DATA/"calibration"),indent=2))
