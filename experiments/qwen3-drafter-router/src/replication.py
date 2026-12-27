"""Independent 300-prompt evaluation. All 6^6 resamples keep the complete article cluster."""
import json
from analyze import one_summary
from audit import audit_stage, load_processes
from evidence import DATA, ROOT, check_replication, check_runs, read


def summarize():
    check_runs()
    panel = check_replication()
    clusters = {int(r["block"]): int(r["cluster"]) for r in panel}
    rows, evs = audit_stage("replication", panel)
    modes = read(DATA / "replication/stage.json")["modes"]
    result = one_summary(rows, modes, evs, load_processes("replication"), clusters=clusters)
    result["cluster_by_block"] = [clusters[b] for b in range(30)]
    return result


if __name__ == "__main__":
    data = summarize()
    dest = ROOT / "analysis/replication.json"
    dest.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
    for mode, s in data["methods"].items():
        print(f"{mode:15} {s['tps']:.3f} TPS, different IDs {s['token_mismatches']}, stops {s['stop_mismatches']}")
    for mode, c in data["comparison"].items():
        print(mode, c["effect_pct"], c["ci95_pct"], c["ci99_pct"])
