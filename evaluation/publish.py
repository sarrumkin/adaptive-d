"""Generate the release tables and task chart from the audited summary."""
import argparse
from math import ceil
from pathlib import Path

from .design import ROOT, read
from .traces import HEADS, ROUTED

TASKS = (("translation", "Translation"), ("qa", "QA"), ("math", "Math"), ("code", "Code"))
NAMES = dict(ar="AR", full="Full", fr32="FR32", russian="Russian", python="Python", spanish="Spanish",
             once="Once", round="Round", general="Round (Full + FR32)", specialists="Round (8K)")


def name(mode):
    if mode in NAMES:
        return NAMES[mode]
    family, *params = mode.split("-")
    if family == "ngram":
        return f"n-gram ({', '.join(params)})"
    label = {"dspark": "DSpark", "dflash2": "DFlash2", "eagle3": "EAGLE-3"}[family]
    return f"{label} K{params[0]}"


def chart(data):
    """Fixed and Round share the same AR reference and a zero-based horizontal axis."""
    fixed = data["selected"]["fixed"]
    family = data["test"]["families"]
    values = [[family[key][m]["versus_ar"] for m in (fixed, "round")] for key, _ in TASKS]
    ticks = max(6, ceil((max(map(max, values)) + .15) * 4))
    scale = 630 / (ticks / 4)
    colors = ("#89a9c3", "#08725d")
    lines = [
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 910 440" role="img" '
        'aria-labelledby="title description">',
        '<title id="title">Decoding speedup by task</title>',
        f'<desc id="description">Fixed uses {name(fixed)} throughout. Round selects a vocabulary '
        'on every draft. Speedup is relative to greedy AR on the same tasks.</desc>',
        '<rect width="910" height="440" rx="8" fill="#ffffff"/>',
        '<g font-family="Helvetica,Arial,sans-serif" fill="#152f40" font-size="16">',
        '<text x="27" y="33" font-weight="bold" font-size="21">Decoding speedup by task</text>',
        f'<rect x="428" y="20" width="23" height="13" fill="{colors[0]}"/>',
        f'<text x="460" y="33">Fixed ({name(fixed)})</text>',
        f'<rect x="626" y="20" width="23" height="13" fill="{colors[1]}"/>',
        '<text x="658" y="33">Round</text>',
        '<path d="M759 27h28" stroke="#152f40" stroke-width="2" stroke-dasharray="4 3"/>',
        '<text x="795" y="33">AR (1×)</text>',
    ]
    for tick in range(ticks+1):
        x = 155 + scale*tick/4
        lines.append(f'<path d="M{x:.2f} 59v322" stroke="#dde5ea"/>')
        lines.append(f'<text x="{x:.2f}" y="412" text-anchor="middle" fill="#4d6677">{tick/4:g}×</text>')
    for i, (_, task) in enumerate(TASKS):
        y = 100 + 80*i
        lines.append(f'<text x="135" y="{y+5}" text-anchor="end" font-weight="bold">{task}</text>')
        for j, ratio in enumerate(values[i]):
            width = scale*ratio
            top = y - 24 + 27*j
            lines.append(f'<rect x="155" y="{top}" width="{width:.2f}" height="21" fill="{colors[j]}"/>')
            lines.append(f'<text x="877" y="{top+16}" text-anchor="end">{ratio:.3f}×</text>')
    lines.extend([f'<path d="M{155+scale:.2f} 59v322" stroke="#152f40" stroke-width="2" '
                  'stroke-dasharray="5 4"/>', '</g>', '</svg>'])
    return "\n".join(lines) + "\n"


def line(*cells):
    return "| " + " | ".join(map(str, cells)) + " |"


def table(headers, rows):
    return [line(*headers), line("---", *(["---:"]*(len(headers)-1))),
            *(line(*r) for r in rows), ""]


def performance(rows):
    for method, m in rows.items():
        first, second = m["tps_by_pass"]
        yield [name(method), f'{m["tps"]:.2f}', f'{m["versus_ar"]:.3f}×', f"{first:.2f}", f"{second:.2f}",
               f'{m["mean_response_s"]:.3f}', f'{m["p95_response_s"]:.3f}', f'{m["completion_s"]:.1f}']


def comparisons(items):
    for c in items:
        low, high = c["ci95_pct"]
        yield [f'{name(c["candidate"])} vs {name(c["reference"])}', f'{c["delta_pct"]:+.2f}%',
               f"{low:+.2f} to {high:+.2f}", f'{c["wins"]}/{c["blocks"]}']


def measurements(data):
    fixed = name(data["selected"]["fixed"])
    fixed8 = name(data["selected"]["fixed8"])
    lines = [
        "# Original Adaptive-DSpark study on Qwen3-1.7B", "",
        "**Round** is Adaptive-DSpark. **Once** keeps the first router decision. "
        "Full uses the full vocabulary in the same DSpark K4 engine. "
        "See the [joint Qwen study](../../results/dflash2/README.md) for Adaptive-DFlash2.", "",
        f"Calibration selected **{fixed}** as Fixed and **{fixed8}** as the best fixed 8K head. "
        "These choices are shared across tasks and held-out panels.", "",
        "Decode TPS pools output IDs after the first token, including subsequent EOS, over the server's "
        "decode seconds. Response time spans submission through parsing of the complete HTTP response. "
        "The sum excludes startup and warm-up. One request was active at a time.", "",
        "The paired bootstrap resamples 12 blocks, keeping both passes together. A win means the first "
        "method had higher pooled TPS in that block. Only Round versus Fixed on the main test is primary. "
        "The remaining intervals are descriptive.", ""]
    for key, heading in [("test", "Main test"), ("mixed", "Mixed")]:
        result = data[key]
        methods = result["methods"]
        lines += [f"## {heading}", "",
                  f'{methods["ar"]["responses"]} responses per method across two passes. '
                  f'Mean server startup {result["mean_startup_s"]:.3f} s and '
                  f'warm-up {result["mean_warmup_s"]:.3f} s across the panel.', ""]
        lines += table(["Method", "TPS", "vs AR", "Pass 1", "Pass 2", "Mean s", "P95 s", "Sum s"],
                       performance(methods))
        lines += table(["Comparison", "TPS change", "95% CI (%)", "Wins"], comparisons(result["contrasts"]))
        lines += ["### Drafts and outputs", "",
                  "Mismatch counts use the paired greedy AR response on the same pass. "
                  "All responses contribute to speed, including divergent ones.", ""]
        lines += table(["Method", "Counted IDs", "Decode s", "Accepted / proposed", "Different IDs",
                        "Different stop", "Either"],
                       ([name(m), x["counted_tokens"], f'{x["decode_s"]:.3f}',
                         f'{x["accepted"]} / {x["proposed"]}' if x["proposed"] else "—",
                         x["mismatched_ids"], x["mismatched_stops"], x["mismatched_pairs"]]
                        for m, x in methods.items()))
        lines += ["### Routing", "", "Head columns count actual rounds over both passes. "
                  "A response with a switch used at least two heads.", ""]
        stats = result["routing"]
        lines += table(["Method", *(name(h) for h in HEADS), "Switches", "Responses with a switch", "µs/round"],
                       ([name(m), *(stats[m]["choices"].get(h, 0) for h in HEADS), stats[m]["switches"],
                         f'{stats[m]["switched_responses"]}/{stats[m]["responses"]}',
                         f'{stats[m]["mean_decision_us_per_round"]:.1f}'] for m in ROUTED))
        lines += ["Decision time includes reading the target state, features and the MLP. "
                  "Once records zero for rounds that reuse its first decision.", ""]
        if key == "test":
            lines += ["#### Round choices by workload", "",
                      "Counts describe the observed decisions. Language direction and task labels "
                      "come from the input index after decoding and are never passed to the router.", ""]
            lines += table(["Workload", *(name(h) for h in HEADS)],
                           ([label, *(counts.get(h, 0) for h in HEADS)]
                            for label, counts in sorted(stats["round"]["by_workload"].items())))
            lines += ["#### Mean accepted draft tokens per verification", ""]
            baseline = data["selected"]["fixed"]
            lines += table(["Task", f"Fixed ({fixed})", "Once", "Round"],
                           ([label, *(f'{result["families"][task][m]["accepted_per_round"]:.2f}'
                                      for m in (baseline, "once", "round"))] for task, label in TASKS))
        lines += ["### Task checks", "", "First pass only. Code checks do not execute model outputs.", ""]
        if key == "test":
            lines += table(["Method", "Mean sentence chrF2", "QA exact", "Math exact", "Code syntax + name"],
                           ([name(m), f'{q["translation"]["value"]:.2f}',
                             *(f'{q[k]["value"]}/{q[k]["n"]}' for k in ("qa", "math", "code"))]
                            for m, q in result["quality"].items()))
        else:
            lines += ["A structural pass requires letters on both sides of one Python block and a "
                      "parseable function with the requested name. Language, meaning and behavior "
                      "on example inputs are unchecked.", ""]
            lines += table(["Method", "Text, Python function, text"],
                           ([name(m), f'{q["mixed"]["value"]}/{q["mixed"]["n"]}']
                            for m, q in result["quality"].items()))
            lines += ["#### Round decisions by response section", "",
                      "First pass only. The first position after each anchor determines the section. "
                      "One pair of fences defines the code span even if a structural check fails. "
                      "Ambiguous fences and out-of-range positions remain unclassified.", ""]
            lines += table(["Section", *(name(h) for h in HEADS)],
                           ([section, *(counts.get(h, 0) for h in HEADS)]
                            for section, counts in result["section_choices"].items()))
    lines += ["## Calibration checks", "", "These estimates use six tuning blocks and one pass. "
              "The stock comparison and the live policy checks were separate runs.", ""]
    lines += table(["Comparison", "TPS change", "95% CI (%)", "Wins"],
                   comparisons(data["calibration"][k] for k in
                               ("full_vs_stock", "round_vs_fixed", "round_vs_once", "round_vs_general")))
    lines += ["[Audited summary](summary.json) · [Protocol](../../evaluation/protocols/dspark.md) · "
              "[Reproduction](../../evaluation/README.md)", ""]
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--summary", type=Path, default=ROOT / "build/analysis/summary.json")
    parser.add_argument("--out", type=Path, default=ROOT / "build/analysis")
    args = parser.parse_args()
    data = read(args.summary)
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "task-speed.svg").write_text(chart(data), encoding="utf-8")
    (args.out / "measurements.md").write_text(measurements(data), encoding="utf-8")


if __name__ == "__main__":
    main()
