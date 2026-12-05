"""Recompute the workload sensitivity of the three public panels from paired rows."""

import json
from pathlib import Path


DATA = Path(__file__).resolve().parents[2] / "benchmarks" / "multidomain"
TRANSLATIONS = {"FLORES-en-ru", "FLORES-ru-es"}


def read_rows(stage):
    with (DATA / stage / "rows.jsonl").open() as source:
        return [json.loads(line) for line in source]


def totals(pairs):
    tokens = sum(stock["timings"]["predicted_n"] - 1 for stock, _ in pairs)
    stock_s = sum(stock["timings"]["predicted_ms"] for stock, _ in pairs) / 1000
    routed_s = sum(routed["timings"]["predicted_ms"] for _, routed in pairs) / 1000
    return {
        "requests": len(pairs),
        "tokens": tokens,
        "stock_seconds": stock_s,
        "routed_seconds": routed_s,
        "saved_seconds": stock_s - routed_s,
        "stock_tps": tokens / stock_s,
        "routed_tps": tokens / routed_s,
        "gain_pct": 100 * (stock_s / routed_s - 1),
    }


def review_panel(stage, mode):
    rows = [r for r in read_rows(stage) if not r["cell"].startswith(("probe-", "quote-"))]
    paired_modes = []
    for selected in ("stock", mode):
        selected_rows = [r for r in rows if r["mode"] == selected]
        keyed = {(r["block"], r["id"]): r for r in selected_rows}
        assert len(keyed) == len(selected_rows)
        paired_modes.append(keyed)
    stock, routed = paired_modes
    assert stock.keys() == routed.keys()
    pairs = [(stock[key], routed[key]) for key in sorted(stock)]
    for baseline, candidate in pairs:
        assert baseline["tokens"] == candidate["tokens"]
        assert baseline["native_stop"] == candidate["native_stop"]
        assert baseline["cell"] == candidate["cell"]
        assert len(baseline["tokens"]) == baseline["timings"]["predicted_n"] == candidate["timings"]["predicted_n"]

    both_translations = [p for p in pairs if p[0]["cell"] in TRANSLATIONS]
    other_tasks = [p for p in pairs if p[0]["cell"] not in TRANSLATIONS]
    blocks = sorted({r["block"] for r, _ in pairs})
    return {
        "mode": mode,
        "all": totals(pairs),
        "translated_into_russian_or_spanish": totals(both_translations),
        "other_eight_tasks": totals(other_tasks),
        "gain_pct_by_block": [totals([p for p in pairs if p[0]["block"] == b])["gain_pct"] for b in blocks],
        "gain_pct_omitting_each_block": [totals([p for p in pairs if p[0]["block"] != b])["gain_pct"] for b in blocks],
    }


def calibration_agreement():
    rows = read_rows("calibration")
    times = {(r["id"], r["mode"]): r["timings"]["predicted_ms"] for r in rows}
    heads = ("stock", "gazeta", "spanish", "python")
    panel = json.loads((DATA / "calibration" / "panel.json").read_text())
    items = [item for block in panel for item in block["items"]]
    agreements = sum(
        times[item["id"], item["expected"]] == min(times[item["id"], h] for h in heads)
        for item in items
    )
    return {"fastest_observed_head_matches_label": agreements, "requests": len(items)}


if __name__ == "__main__":
    stages = {"data": "guarded", "confirmation": "quoted", "open-set": "open"}
    report = {stage: review_panel(stage, mode) for stage, mode in stages.items()}
    report["calibration"] = calibration_agreement()
    print(json.dumps(report, indent=2))
