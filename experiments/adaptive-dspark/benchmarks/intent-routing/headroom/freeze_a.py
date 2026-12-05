"""Freeze the fixed comparator and per-request choices using only completed pass A rows."""
import argparse
import gzip
import hashlib
import json
from pathlib import Path

HERE=Path(__file__).resolve().parent
MODES=("ar","stock","gazeta","spanish","python")


def select(path, panel, run):
    observed={}
    outputs={}
    digest=hashlib.sha256()
    ids={r["id"]:(r["block"],r["family"]) for r in panel}
    raw=gzip.decompress(path.read_bytes()) if path.suffix==".gz" else path.read_bytes()
    for line in raw.splitlines(keepends=True):
        row=json.loads(line)
        if row["pass"]!="A":
            continue
        mode,uid=row["mode"],row["id"]
        assert mode in MODES and ids[uid]==(row["block"],row["family"])
        assert (uid,mode) not in observed
        timing=row["timings"]
        tokens=timing["predicted_n"]-1
        assert tokens==len(row["tokens"])-1 and tokens>=0 and timing["predicted_ms"]>0
        observed[uid,mode]=(tokens,timing["predicted_ms"]/1000)
        outputs[uid,mode]=(row["tokens"],row["native_stop"])
        digest.update(line)
    if len(observed)!=len(ids)*len(MODES):
        raise ValueError(f"Pass A has {len(observed)} accepted rows, expected {len(ids)*len(MODES)}")
    total={}
    for mode in MODES:
        tokens=sum(observed[uid,mode][0] for uid in ids)
        seconds=sum(observed[uid,mode][1] for uid in ids)
        total[mode]=dict(decode_tokens=tokens,decode_s=seconds,tps=tokens/seconds)
    fixed=max(MODES,key=lambda m:total[m]["tps"])
    def rate(uid,mode):
        n,t=observed[uid,mode]
        return n/t
    heads={uid:max(MODES[1:],key=lambda mode:rate(uid,mode)) for uid in ids}
    differences=[]
    for uid in ids:
        ref,ref_stop=outputs[uid,"ar"]
        for mode in MODES[1:]:
            tokens,stop=outputs[uid,mode]
            if (ref,ref_stop)!=(tokens,stop):
                common=min(len(ref),len(tokens))
                diff=[i for i in range(common) if ref[i]!=tokens[i]]
                first=diff[0] if diff else (common if len(ref)!=len(tokens) else None)
                differences.append(dict(id=uid,mode=mode,ar_stop=ref_stop,head_stop=stop,ar_n=len(ref),
                    head_n=len(tokens),different_positions=len(diff)+abs(len(ref)-len(tokens)),
                    first_different_position_zero_based=first))
    return dict(pass_A_source=run["run_id"],measured_commit=run["commit"],
        pass_A_rows=len(observed),pass_A_rows_sha256=digest.hexdigest(),fixed=fixed,totals=total,heads=heads,
        exact_pairs=len(ids)*len(MODES[1:]),mismatches_to_greedy_ar=differences)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("rows",type=Path)
    p.add_argument("run_id")
    p.add_argument("out",type=Path)
    args=p.parse_args()
    record,=[r for r in json.loads((HERE/"runs.json").read_bytes()) if r["run_id"]==args.run_id]
    selection=select(args.rows,json.loads((HERE/"calibration.json").read_bytes()),record)
    if args.out.exists():
        assert json.loads(args.out.read_bytes())==selection,"Existing selection differs"
    else:
        args.out.write_text(json.dumps(selection,ensure_ascii=False,indent=2)+"\n")
    print(selection["fixed"],selection["pass_A_rows"],selection["pass_A_rows_sha256"])
