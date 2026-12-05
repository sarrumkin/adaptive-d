"""Recompute the admission decision from the three local ORX measurements."""
import json
from pathlib import Path

from screen import summarize

base = Path(__file__).resolve().parent
result = {}
for mode in ("rules", "s1", "nli"):
    log = (base / "data" / f"{mode}.log").read_text().splitlines()
    reported, = [json.loads(line[7:]) for line in log if line.startswith("RESULT ")]
    rows = [json.loads(line) for line in (base / "data" / f"{mode}.jsonl").read_text().splitlines()]
    assert len({r["id"] for r in rows}) == len(rows) == 96
    assert all(len(r["ms"]) == 3 for r in rows)
    stats = summarize(rows)
    assert all(stats[k] == reported[k] for k in stats)
    stats["load_s"] = reported["load_s"]
    for panel in ("public", "contrast"):
        part = [r for r in rows if r["panel"] == panel]
        groups = sorted({r["group"] for r in part})
        stats[panel]["blocks_correct_total"] = {
            g: [sum(r["pred"] == r["gold"] for r in part if r["group"] == g),
                sum(r["group"] == g for r in part)] for g in groups}
    for panel, field, key in (("public", "by_task", lambda r: r["id"].split("/")[0]),
                             ("contrast", "by_language", lambda r: r["id"].split("/")[-1])):
        part = [r for r in rows if r["panel"] == panel]
        stats[panel][field] = {
            name: [sum(r["pred"] == r["gold"] for r in part if key(r) == name),
                   sum(key(r) == name for r in part)]
            for name in sorted({key(r) for r in part})}
    result[mode] = stats
    if mode != "rules":
        stats["passes"] = {
            "diagnostic_gain": stats["contrast"]["macro_f1"] - result["rules"]["contrast"]["macro_f1"] >= 0.05,
            "public_noninferiority": stats["public"]["macro_f1"] >= result["rules"]["public"]["macro_f1"] - 0.02,
            "public_latency": stats["public"]["p95_ms"] <= 50,
        }

(base / "summary.json").write_text(json.dumps(result, indent=2) + "\n")
