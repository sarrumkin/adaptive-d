"""Generate the tables for the matched DFlash2 measurements after offline validation."""
import argparse
import json

from evaluation.design import read
from evaluation.traces import HEADS
from .design import OLD, STOCK
from .replay import RESULTS, replay

NAMES = dict(zip(HEADS, ("Full", "FR32", "Russian", "Python", "Spanish")))
NAMES.update({"ar": "AR", "ngram-2-4": "n-gram (2, 4)", "dspark-3": "DSpark K3",
              STOCK: "DFlash2 K4", "eagle3-1": "EAGLE-3 K1", OLD: "Adaptive-DSpark",
              "once": "Route once", "round": "Adaptive-DFlash2", "general": "Full + FR32",
              "specialists": "8K only", "shadow": "Fixed with router overhead",
              "transfer": "DSpark weights"})
PANELS = {"test": "Registered test", "subset108": "Paper subset", "mixed": "Mixed",
          "python_heldout": "HumanEval excluding training and calibration tasks",
          "python_all": "Full HumanEval", "python_unseen": "HumanEval excluding all prior panels"}
TASKS = {"translation": "Translation", "qa": "Passage QA", "math": "Math",
         "code": "Code", "mixed": "Mixed"}
REGIONS = {"explanation": "Explanation", "code": "Python block", "walkthrough": "Walkthrough",
           "unclassified": "Outside labeled regions"}


def num(x, n=2, sign=False):
    if x is None:
        return "—"
    return format(x, f"{'+' if sign else ''}.{n}f").replace("-", "−")


def pct(x):
    return num(x, sign=True) + "%"


def table(headers, rows, text_columns=1):
    def line(values):
        assert len(values) == len(headers)
        return "| " + " | ".join(map(str, values)) + " |"

    return "\n".join([line(headers), line(["---"]*text_columns + ["---:"]*(len(headers)-text_columns)),
                      *[line(row) for row in rows]])


def contrasts(comps):
    seen = set()
    for key, c in comps.items():
        a, b = c["candidate"], c["reference"]
        if (a, b) in seen:
            continue
        seen.add((a, b))
        lo, hi = c["ci95_pct"]
        title = NAMES[a] + " / " + NAMES[b]
        if key.startswith("H"):
            title = f"{key} · {title}"
        yield [title, pct(c["delta_pct"]), f"{pct(lo)} … {pct(hi)}",
               *map(pct, c["by_pass_pct"]), f"{c['wins']}/{c['blocks']}",
               "yes" if c["both_match_ar"] else "no"]


def distribution(choices):
    total = sum(choices.values())
    return [num(100*choices.get(h, 0)/total, 1) if total else "—" for h in HEADS]


def task_value(item):
    return num(item["value"]) if item["metric"] == "chrf2" else f"{item['value']}/{item['n']}"


def panel_tables(name, panel, selected):
    methods = panel["methods"]
    order = sorted(methods, key=lambda mode: -methods[mode]["tps"])
    yield f"## {PANELS[name]}"
    count = f"{panel['prompts']} distinct prompts"
    yield count + (" after excluding Spanish-to-German translations." if name == "subset108" else ".")
    yield table(["Comparison", "TPS change", "95% CI", "Pass 1", "Pass 2", "Blocks won", "Both match AR"],
                contrasts(panel["comparisons"]))
    yield table(["Method", "Tokens/s", "vs. AR", "Mean response, ms", "p95, ms", "Rounds", "Accepted per round",
                 "Output per round", "ms per round", "AR mismatches", "At limit"],
                ([NAMES[m], num(t["tps"]), num(t["versus_ar"], 3)+"×", num(1000*t["mean_response_s"], 1),
                  num(1000*t["p95_response_s"], 1), t["rounds"] or "—", num(t.get("accepted_per_round"), 3),
                  num(t["tokens_per_round"], 3), num(t.get("round_ms")), t["mismatched_pairs"], t["limited"]]
                 for m in order for t in (methods[m],)))
    yield table(["Method", *[NAMES[h]+", %" for h in HEADS], "Switches", "Responses with switches", "Decision, µs per round"],
                ([NAMES[m], *distribution(t["choices"]), t["switches"],
                  f"{t['switched_responses']}/{t['with_draft']}", num(t["mean_decision_us"])]
                 for m in order for t in (methods[m],) if "choices" in t))
    if name == "test":
        fixed = selected["fixed"]
        yield "### By task family"
        focus = list(dict.fromkeys(["round", fixed, "once", STOCK, OLD, "ngram-2-4", "ar"]))
        yield table(["Tokens/s", *(NAMES[m] for m in focus)],
                    ([TASKS[f], *[num(rates[m]) for m in focus]] for f, rates in panel["families"].items()))
        yield table(["Adaptive-DFlash2 choices", *[NAMES[h]+", %" for h in HEADS], "Rounds"],
                    ([task, *distribution(counts), sum(counts.values())]
                     for task, counts in sorted(methods["round"]["by_task"].items())))
    if name == "mixed":
        yield "### Adaptive-DFlash2 choices by response region on pass 1"
        yield table(["Region of first token after anchor", *[NAMES[h]+", %" for h in HEADS], "Rounds"],
                    ([REGIONS[part], *distribution(counts), sum(counts.values())]
                     for part, counts in methods["round"]["first_pass_regions"].items()))
    if name != "subset108":
        q = panel["quality"]
        tasks = list(panel["families"])
        yield table(["Pass 1", *[TASKS[t] for t in tasks]],
                    ([NAMES[m], *[task_value(q[m][t]) for t in tasks]] for m in order))


def mismatches(result):
    by_panel = {"Calibration": result["calibration_differences"],
                "Policy validation on calibration prompts": {m: s["differences"]
                                                    for m, s in result["validation"]["methods"].items()}}
    for key in ("test", "mixed", "python_all"):
        if key in result["panels"]:
            by_panel[PANELS[key]] = {m: s["differences"] for m, s in result["panels"][key]["methods"].items()}
    for panel, by_mode in by_panel.items():
        groups = {}
        for mode, diffs in by_mode.items():
            for d in diffs:
                key = (d["id"], d["rep"]+1, d["first_token"], d["ar_token"], d["token"],
                       d["ar_length"], d["length"], d["ar_stop"], d["stop"])
                groups.setdefault(key, []).append(NAMES[mode])
        if not groups:
            continue
        yield "### " + panel
        yield table(["Task", "Methods", "Pass", "Position", "AR ID", "Method ID", "AR length", "Length", "AR stop", "Stop"],
                    ([k[0], ", ".join(names), *["—" if t is None else t for t in k[1:]]]
                     for k, names in groups.items()), text_columns=2)


def generate(result):
    selected = result["selected"]
    fixed = NAMES[selected["fixed"]]
    yield "# Qwen3-1.7B · joint measurements of Adaptive-DFlash2 and Adaptive-DSpark"
    yield ("[Paper subset](#paper-subset) · [Full HumanEval](#full-humaneval) · "
           "[Study design](../../evaluation/protocols/dflash2.md) · [Interpretation](README.md)")
    compact = NAMES[selected["compact"]]
    selection = f"Calibration selected {fixed} as the fastest fixed vocabulary"
    if compact != fixed:
        selection += f", {compact} as the fastest pruned one"
    yield (f"{selection} and {NAMES[selected['fixed8']]} as the fastest 8K vocabulary. "
           "We locked these choices before testing. All vocabulary variants use DFlash2 unless labeled DSpark.")
    yield ("The difference is 100 × (first method’s TPS / second method’s TPS − 1). "
           f"The paired bootstrap resamples whole blocks with both passes, using {result['resamples']:,} "
           f"draws and seed {result['seed']}. H2 on all 120 prompts is primary. Other intervals are descriptive. "
           "Both match AR means both methods reproduced every greedy token ID and stop reason. "
           "Throughput includes all responses, including any mismatches.")
    yield ("Decode throughput excludes the first token of each response. Response times include prompt processing. "
           "Accepted per round counts consecutive accepted proposals. Output per round counts actual timed tokens. "
           "For n-gram, rounds exclude steps without a match. Mismatches and length limits cover both passes. "
           "Head shares use all draft rounds. Decision time includes feature extraction and counts reused "
           "decisions as zero for Route once.")
    yield ("First-pass quality uses mean sentence chrF2 for translation. The other columns count successes "
           "on passage answer matching, completed numeric answers, syntax and function name checks, "
           "or the requested Mixed structure. We did not execute generated code.")
    for name, panel in result["panels"].items():
        yield from panel_tables(name, panel, selected)
    yield "## Differences from AR"
    details = list(mismatches(result))
    if details:
        yield ("Pass and position numbers start at one. Methods share a row when the first difference, "
               "output lengths and stop reasons coincide. A missing ID marks the end of the sequence. "
               "Each panel appears once, with its subsets omitted here.")
        yield from details
    else:
        yield "All checked token sequences and stop reasons matched AR."


def render(summary):
    return "\n\n".join(generate(summary)) + "\n"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    if not __debug__:
        parser.error("Verification requires assertions")
    stats = replay()
    assert json.loads(json.dumps(stats, allow_nan=False)) == read(RESULTS / "summary.json")
    assert set(stats["panels"]) == set(PANELS)
    output = RESULTS / "measurements.md"
    content = render(stats)
    if args.check:
        assert output.read_text() == content
    else:
        output.write_text(content)
    print(output)
