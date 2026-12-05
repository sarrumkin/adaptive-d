"""Cross-repeat selection and block-paired uncertainty for the DSpark headroom test."""
import json
from pathlib import Path
import numpy as np

MODES = ("ar", "stock", "gazeta", "spanish", "python")
HEADS = MODES[1:]


def summarize(rows, items):
    ids = [r["id"] for r in items]
    assert len(set(ids)) == len(ids) == 48
    table = {(r["pass"], r["mode"], r["id"]): r for r in rows}
    assert len(table) == len(rows) == 480
    def totals(rs):
        return np.array([sum(r["timings"]["predicted_n"] - 1 for r in rs),
                         sum(r["timings"]["predicted_ms"] / 1000 for r in rs)])
    def rate(pair):
        return float(pair[0] / pair[1])
    def fixed(rep, mode, keys=ids):
        return rate(totals([table[rep, mode, k] for k in keys]))
    fastest = max(MODES, key=lambda mode: fixed("A", mode))
    def choose(rep, k, modes):
        return max(modes, key=lambda m: fixed(rep, m, [k]))
    allowed = {"bcb": ("stock","python"), "ru": ("stock","gazeta"), "es": ("stock","spanish")}
    by_family = {}
    family_heads = {}
    for family in allowed:
        keys = [r["id"] for r in items if r["family"] == family]
        family_heads[family] = max(HEADS, key=lambda m: fixed("A", m, keys))
        by_family[family] = {rep: {m: fixed(rep, m, keys) for m in MODES} for rep in ("A","B")}
    routes = {
        "selected_A": [choose("A",k,HEADS) for k in ids],
        "eligible_A": [choose("A",r["id"],allowed[r["family"]]) for r in items],
        "family_A": [family_heads[r["family"]] for r in items],
        "optimistic_B": [choose("B",k,HEADS) for k in ids],
        "fixed_A": [fastest] * len(ids),
    }
    rng = np.random.default_rng(41205)
    draws = rng.integers(0,8,(20000,8))
    def blocks(route):
        return np.array([totals([table["B",m,k] for m,k,it in zip(route,ids,items)
                                 if it["block"]==b]) for b in range(1,9)])
    control = blocks(routes["fixed_A"])
    denom = control[draws].sum(axis=1)
    contrasts = {}
    for name, route in routes.items():
        bx = blocks(route)
        num = bx[draws].sum(axis=1)
        ratio = (num[:,0]/num[:,1]) / (denom[:,0]/denom[:,1])
        contrasts[name] = dict(tps=rate(bx.sum(axis=0)), ratio=rate(bx.sum(axis=0))/rate(control.sum(axis=0)),
                                ci=np.quantile(ratio,[.025,.975]).tolist(),block_tokens_seconds=bx.tolist())
    failures = []
    for rep in ("A","B"):
        for k in ids:
            ref=table[rep,"ar",k]
            for m in HEADS:
                r=table[rep,m,k]
                if (r["tokens"],r["native_stop"])!=(ref["tokens"],ref["native_stop"]):
                    failures.append([rep,m,k])
    ar_drift = [k for k in ids if any(table["A","ar",k][f] != table["B","ar",k][f]
                                       for f in ("tokens","native_stop"))]
    effect = contrasts["selected_A"]
    return dict(n=len(rows),fixed=fastest,by_family=by_family,
                pooled={rep:{m:fixed(rep,m) for m in MODES} for rep in ("A","B")},
                contrasts=contrasts, routes={k:dict(zip(ids,v)) for k,v in routes.items()},
                head_agreement=sum(a==b for a,b in zip(routes["selected_A"],routes["optimistic_B"])),
                mismatch=failures,exact_pairs=len(HEADS)*2*len(ids),ar_drift=ar_drift,
                # The speed gate in section 2 governs admission to the live routing test.
                # Preserve the measured runner's stricter joint flag for provenance.
                section2_speed_gate=effect["ratio"]>=1.03 and effect["ci"][0]>1,
                exact_to_ar=not failures, ar_repeatable=not ar_drift,
                passes=not failures and not ar_drift and effect["ratio"]>=1.03 and effect["ci"][0]>1)


if __name__ == "__main__":
    import argparse
    parser=argparse.ArgumentParser()
    parser.add_argument("rows",type=Path)
    parser.add_argument("panel",type=Path)
    opts=parser.parse_args()
    print(json.dumps(summarize([json.loads(l) for l in opts.rows.read_text().splitlines()],
                               json.loads(opts.panel.read_bytes())), indent=2))
