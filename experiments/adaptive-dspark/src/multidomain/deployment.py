"""Apply the preregistered client admission and speed criteria to both independent panels."""
import json
from pathlib import Path
from open_set import CapabilityRouter

DATA = Path(__file__).resolve().parents[2] / "benchmarks" / "multidomain"


def evidence(stage, policy):
    folder = DATA / stage
    summary = json.loads((folder / "summary.json").read_bytes())
    items = {
        item["id"]: item
        for block in json.loads((folder / "panel.json").read_bytes())
        for item in block["items"]
    }
    rows = [row for row in map(json.loads, (folder / "rows.jsonl").read_text().splitlines())
            if row["mode"] == policy]
    assert len(rows) == len(items) == len({row["id"] for row in rows})
    groups = {}
    router = CapabilityRouter(library=DATA.parents[3] / "tmp/multidomain-input/langid.dylib")
    for row in rows:
        item = items[row["id"]]
        group = "diagnostics" if item["cell"].startswith(("quote-", "probe-")) else "public_benchmarks"
        group_counts = groups.setdefault(group, {})
        decisions = {policy: row["head"]}
        if policy == "open":
            decisions["quoted"] = router.predict(item["prompt"], "quoted")
        for method, head in decisions.items():
            counts = group_counts.setdefault(method, dict(requests=0, expected_head=0, unsupported=0,
                                                           false_specialists=0, correct_supported=0))
            counts["requests"] += 1
            counts["expected_head"] += head == item["expected"]
            if item["expected"] == "stock":
                counts["unsupported"] += 1
                counts["false_specialists"] += head != "stock"
            else:
                counts["correct_supported"] += head == item["expected"]
    diag = groups["diagnostics"][policy]
    public = groups["public_benchmarks"][policy]
    assert public["requests"] == 60 and public["unsupported"] == 30
    mismatches = len(summary["mismatches"][policy])
    if policy == "quoted":
        assert diag["requests"] == 12
        routing_pass = diag["expected_head"] == diag["requests"]
    else:
        assert diag["requests"] == 24 and diag["unsupported"] == 12
        routing_pass = diag["false_specialists"] == 0 and diag["correct_supported"] >= 9 and public["false_specialists"] == 0
    speed = summary["over_stock"]["benchmarks"][policy]["tps"]
    return dict(admitted=bool(routing_pass and mismatches == 0), evidence=stage+"/summary.json",
                prompts=groups, vs_ar_mismatches=mismatches,
                speed_threshold_met=speed["ratio"] >= 1.03 and speed["ci95"][0] > 1)


def release_decision():
    quoted = evidence("confirmation", "quoted")
    general = evidence("open-set", "open")
    policy = "open" if general["admitted"] else ("quoted" if quoted["admitted"] else "stock")
    return dict(policy=policy, open=general, quoted=quoted)


if __name__ == "__main__":
    print(json.dumps(release_decision(), indent=2))
