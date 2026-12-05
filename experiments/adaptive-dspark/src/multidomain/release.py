"""Freeze the production policy before public timings, using development data only."""
import csv,json
from pathlib import Path
from guarded import GuardedRouter
DATA = Path(__file__).resolve().parents[2] / "benchmarks" / "multidomain"
def run():
    model=GuardedRouter(library=DATA.parents[3]/"tmp/multidomain-input/langid.dylib")
    assert model.score_language
    selected=json.loads((DATA/"selection.json").read_bytes())
    rows={(r["mode"],r["id"]):r for r in map(json.loads,(DATA/"calibration/rows.jsonl").read_text().splitlines())}
    cal=[i for b in json.loads((DATA/"calibration/panel.json").read_bytes()) for i in b["items"]]
    held=[(h,s.replace("\\n","\n")) for h,k,s in csv.reader((DATA/"challenge.tsv").read_text().splitlines(),delimiter="\t")]
    d=[(model.predict(i["prompt"],"guarded"),i) for i in cal]
    recs=[rows[h,i["id"]] for h,i in d]
    rate=sum(len(r["tokens"])-1 for r in recs)*1000/sum(r["timings"]["predicted_ms"] for r in recs)
    miss=sum(h!="stock" and i["expected"]=="stock" for h,i in d)
    probes_false=sum(model.predict(q,"guarded")!="stock" and h=="stock" for h,q in held)
    accept=not miss and not probes_false and rate>=.97*selected["candidates"][selected["selected"]]["replay_tps"]
    return dict(policy="guarded" if accept else selected["selected"],primary=selected["selected"],guarded_replay_tps=rate,
                cal_correct=sum(h==i["expected"] for h,i in d),cal_false=miss,development_probe_false=probes_false,
                development_probe_correct=sum(model.predict(q,"guarded")==h for h,q in held))
if __name__=="__main__":print(json.dumps(run(),indent=2))
