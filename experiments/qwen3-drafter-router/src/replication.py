"""Independent 300-prompt evaluation. All 6^6 resamples keep the complete article cluster."""
import argparse
from pathlib import Path
from analyze import one_summary, tables
from audit import audit_stage, load_processes
from evidence import DATA, ROOT, check_replication, check_runs, read


def aggregate(rows, modes, evs, processes):
    panel = check_replication()
    clusters = {int(r["block"]): int(r["cluster"]) for r in panel}
    result = one_summary(rows, modes, evs, processes, clusters=clusters)
    result["cluster_by_block"] = [clusters[b] for b in range(30)]
    return result


def summarize():
    check_runs()
    rows, evs = audit_stage("replication", check_replication())
    modes = read(DATA / "replication/stage.json")["modes"]
    return aggregate(rows, modes, evs, load_processes("replication"))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--out", type=Path, default=ROOT / "analysis/replication")
    args = cli.parse_args()
    data = summarize()
    tables(args.out, data)
    for mode, s in data["methods"].items():
        print(f"{mode:15} {s['tps']:.3f} TPS, different IDs {s['token_mismatches']}, stops {s['stop_mismatches']}")
    for mode, c in data["comparison"].items():
        print(mode, c["effect_pct"], c["ci95_pct"], c["ci99_pct"])
