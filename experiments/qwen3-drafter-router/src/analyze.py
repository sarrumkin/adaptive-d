"""Recompute the predeclared test estimates. Summaries are never used as measurements."""
import argparse
from collections import defaultdict
import csv
import json
from pathlib import Path

import numpy as np

from audit import accepted_per_round, audit_stage, load_processes, tag
from evidence import DATA, ROOT, check_panel, check_runs, read, totals, tps

FAMILIES = ("translation", "qa", "math", "code")
SEED, ITERATIONS = 20261227, 50_000


def group(items, key):
    groups = defaultdict(list)
    for r in items:
        groups[r[key]].append(r)
    return dict(groups)


def percentile(values, p):
    return float(np.quantile(np.asarray(values), p))


def describe(rows):
    n, seconds = totals(rows)
    wall = np.array([r["wall_s"] for r in rows])
    times = [r["timings"] for r in rows]
    rounds = sum(t.get("draft_rounds", 0) for t in times)
    proposed = sum(t.get("draft_n", 0) for t in times)
    accepted = sum(t.get("draft_n_accepted", 0) for t in times)
    return dict(n=len(rows), tokens=n + len(rows), steps=n, decode_s=seconds, tps=n/seconds,
                mean_wall_s=float(wall.mean()), p95_wall_s=percentile(wall, .95),
                mean_prompt_s=sum(t["prompt_ms"] for t in times)/len(rows)/1000,
                limit=sum(r["stop"] == "limit" for r in rows), rounds=rounds,
                proposed=proposed, accepted=accepted,
                accepted_fraction=accepted/proposed if proposed else None,
                steps_per_round=n/rounds if rounds else None,
                ms_per_round=1000*seconds/rounds if rounds else None)


def same(a, b):
    return a["tokens"] == b["tokens"] and a["stop"] == b["stop"]


def divergence(a, b):
    if a["tokens"] == b["tokens"]:
        return None
    return next((i for i, (x, y) in enumerate(zip(a["tokens"], b["tokens"])) if x != y),
                min(len(a["tokens"]), len(b["tokens"])))


def iid(r):
    return r["rep"], r["id"]


def effects(groups, draws, candidate="adaptive"):
    """Resample the same whole blocks including both passes for every mode."""
    boot, pooled, block_rate, leave = {}, {}, {}, {}
    for mode, rows in groups.items():
        by_block = group(rows, "block")
        matrix = np.array([totals(by_block[i]) for i in range(12)])
        summed = matrix.sum(0)
        sample = draws @ matrix
        without = summed - matrix
        boot[mode] = sample[:, 0] / sample[:, 1]
        pooled[mode] = tps(rows)
        block_rate[mode] = matrix[:, 0] / matrix[:, 1]
        leave[mode] = without[:, 0] / without[:, 1]
    result = {}
    for mode in groups:
        if mode == candidate:
            continue
        def gain(data):
            return 100 * (data[candidate] / data[mode] - 1)
        p = gain(boot)
        blocks = gain(block_rate)
        loo = gain(leave)
        paired = dict(effect_pct=gain(pooled), ci95_pct=np.quantile(p, [.025, .975]).tolist(),
                      ci99_pct=np.quantile(p, [.005, .995]).tolist(), block_effect_pct=blocks.tolist(),
                      wins=int((blocks > 0).sum()), loo_range_pct=[float(loo.min()), float(loo.max())])
        result[mode] = paired
    return result


def head_stats(rows, evs):
    count = np.zeros(3, dtype=int)
    accepted = np.zeros((3, 5), dtype=int)
    changes, possible, switched = 0, 0, 0
    compute = []
    transitions = np.zeros((3, 3), dtype=int)
    for r in rows:
        series = evs[tag(r)]
        ev = series[series["request"] == r["position"] + 1]
        h = ev["chosen"]
        count += np.bincount(h, minlength=3)
        lengths = accepted_per_round(ev, r)
        accepted += np.bincount(5*h + lengths, minlength=15).reshape(3, 5)
        transitions += np.bincount(3*h[:-1] + h[1:], minlength=9).reshape(3, 3)
        n = int(np.sum(np.diff(h) != 0))
        changes += n
        possible += max(len(h)-1, 0)
        switched += n > 0
        compute.extend(ev["decision_us"].tolist())
    _, seconds = totals(rows)
    assert int(count.sum()) == sum(r["timings"].get("draft_rounds", 0) for r in rows)
    assert int(accepted.sum(0) @ np.arange(5)) == sum(
        r["timings"].get("draft_n_accepted", 0) for r in rows)
    return dict(requests=len(rows), counts=count.tolist(), fractions=(count/count.sum()).tolist(),
                accepted_histogram=accepted.tolist(),
                switches=changes, possible=possible, switched_requests=switched, transitions=transitions.tolist(),
                mean_decision_us=float(np.mean(compute)), p95_decision_us=percentile(compute, .95),
                decision_s=sum(compute)/1e6, decision_pct=100*sum(compute)/1e6/seconds)


def one_summary(rows, modes, evs, processes):
    groups = group(rows, "mode")
    ref = {iid(r): r for r in groups["ar"]}
    assert len(ref) == 240
    totals_by_mode = {}
    mismatches = []
    for mode in modes:
        sub = groups[mode]
        assert len(sub) == 240 and {iid(r) for r in sub} == set(ref)
        details = describe(sub)
        details["vs_ar"] = details["tps"] / tps(groups["ar"])
        proc = [processes[name] for name in sorted(set(map(tag, sub)))]
        details["mean_startup_s"] = float(np.mean([m["startup_s"] for m in proc]))
        details["mean_warmup_s"] = float(np.mean([m["warm"]["wall_s"] for m in proc]))
        by_pass = group(sub, "rep")
        details["passes"] = [tps(by_pass[p]) for p in (0, 1)]
        paired = {iid(r): r for r in sub}
        details["repeat_mismatches"] = sum(not same(r, paired[(1, r["id"])]) for r in by_pass[0])
        details["families"] = {f: describe(part) for f, part in group(sub, "family").items()}
        details["blocks"] = [tps(part) for _, part in sorted(group(sub, "block").items())]
        details["token_mismatches"] = sum(r["tokens"] != ref[iid(r)]["tokens"] for r in sub)
        details["stop_mismatches"] = sum(r["stop"] != ref[iid(r)]["stop"] for r in sub)
        details["any_mismatch"] = sum(not same(r, ref[iid(r)]) for r in sub)
        for r in sub:
            b = ref[iid(r)]
            if not same(b, r):
                d = divergence(b, r)
                mismatches.append(dict(mode=mode, rep=r["rep"], block=r["block"], id=r["id"],
                                       family=r["family"], first_different_index=d,
                                       ar_stop=b["stop"], other_stop=r["stop"],
                                       ar_length=len(b["tokens"]), other_length=len(r["tokens"])))
        totals_by_mode[mode] = details
    rng = np.random.default_rng(SEED)
    sample = rng.integers(0, 12, size=(ITERATIONS, 12))
    draws = np.zeros_like(sample)
    np.add.at(draws, (np.arange(ITERATIONS)[:, None], sample), 1)
    assert (draws.sum(axis=1) == 12).all()
    comp = effects(groups, draws)
    complete = {iid(r) for r in rows if not same(r, ref[iid(r)])}
    for mode, contrast in comp.items():
        router = {iid(r): r for r in groups["adaptive"]}
        fixed = {iid(r): r for r in groups[mode]}
        exact = [key for key, base in ref.items() if same(router[key], base) and same(fixed[key], base)]
        contrast["both_exact"] = len(exact)
        contrast["exact_pair_pct"] = 100 * (tps([router[k] for k in exact]) /
                                             tps([fixed[k] for k in exact]) - 1) if exact else None
        contrast["direct_disagreements"] = sum(not same(router[k], fixed[k]) for k in ref)
        contrast["pass_pct"] = [100 * (a / b - 1) for a, b in zip(totals_by_mode["adaptive"]["passes"],
                                                                   totals_by_mode[mode]["passes"])]
    common = [r for r in rows if iid(r) not in complete]
    subsets = {}
    selections = {family: [r for r in rows if r["family"] == family] for family in FAMILIES}
    selections.update(no_code=[r for r in rows if r["family"] != "code"], exact_all=common)
    for name, part in selections.items():
        groups_sub = group(part, "mode")
        estimate = {m: tps(s) for m, s in groups_sub.items()}
        paired = effects(groups_sub, draws) if len({r["block"] for r in part}) == 12 else {}
        subsets[name] = dict(n=len(part)//len(modes), tps=estimate, effects=paired)
    adaptive = groups["adaptive"]
    heads = {name: head_stats(sub, evs) for name, sub in group(adaptive, "family").items()}
    heads["all"] = head_stats(adaptive, evs)
    fixed = modes[-2]
    fixed_comparison = effects({m: rows for m, rows in groups.items() if m != "adaptive"},
                               draws, candidate=fixed)
    main = comp[fixed]
    primary = dict(control=fixed, faster=bool(main["effect_pct"] > 0),
                   lower_positive=bool(main["ci95_pct"][0] > 0),
                   exact=main["both_exact"] == 240)
    leadership = dict(highest_observed=all(c["effect_pct"] > 0 for c in comp.values()),
                      simultaneous=all(c["ci99_pct"][0] > 0 for c in comp.values()),
                      all_exact=not complete)
    return dict(methods=totals_by_mode, comparison=comp, fixed_comparison=fixed_comparison,
                subsets=subsets, heads=heads,
                primary=primary, leadership=leadership, mismatches=mismatches,
                unique_divergent_prompts=len(set(m["id"] for m in mismatches)),
                seed=SEED, draws=ITERATIONS)


def tables(target, result):
    target.mkdir(parents=True, exist_ok=True)
    (target/"summary.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    for section in ("methods", "comparison"):
        entries = result[section]
        keys = [k for k, v in next(iter(entries.values())).items() if not isinstance(v, (list, dict))]
        with (target / (section + ".tsv")).open("w") as f:
            writer = csv.writer(f, delimiter="\t", lineterminator="\n")
            bounds = ["lo95", "hi95", "lo99", "hi99"] if section == "comparison" else []
            writer.writerow(["mode", *keys, *bounds])
            for mode, v in entries.items():
                intervals = v["ci95_pct"] + v["ci99_pct"] if bounds else []
                writer.writerow([mode, *[v[k] for k in keys], *intervals])
    with (target/"blocks.tsv").open("w") as f:
        writer = csv.writer(f, delimiter="\t", lineterminator="\n")
        writer.writerow(["block", *result["methods"].keys()])
        for b in range(12):
            writer.writerow([b, *[r["blocks"][b] for r in result["methods"].values()]])
    with (target/"families.tsv").open("w") as f:
        writer = csv.writer(f, delimiter="\t", lineterminator="\n")
        writer.writerow(["family", "n_per_mode", *result["methods"].keys(),
                         "adaptive_vs_fixed_pct", "lo95", "hi95"])
        control = result["primary"]["control"]
        for label, item in result["subsets"].items():
            pair = item["effects"].get(control)
            delta = [pair["effect_pct"], *pair["ci95_pct"]] if pair else [None] * 3
            writer.writerow([label, item["n"], *[item["tps"].get(m) for m in result["methods"]], *delta])


def summarize():
    check_runs()
    rows, evs = audit_stage("test", check_panel())
    return one_summary(rows, read(DATA / "test/stage.json")["modes"], evs, load_processes("test"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=ROOT / "analysis")
    args = parser.parse_args()
    report = summarize()
    tables(args.out, report)
    for name, v in report["methods"].items():
        print(f"{name:15} {v['tps']:.3f} TPS, different IDs {v['token_mismatches']}, stops {v['stop_mismatches']}")
    for name, v in report["comparison"].items():
        print(name, v["effect_pct"], v["ci95_pct"], v["ci99_pct"])
