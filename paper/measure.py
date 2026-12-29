"""Build the paper's numeric TeX inputs from the Qwen and LFM measurements."""
import argparse
import json
import sys
from math import ceil, isclose, isfinite
from pathlib import Path

HERE = Path(__file__).resolve().parent
if __package__ in (None, ""):
    sys.path.insert(0, str(HERE.parent))
from paper.panels import LFM_NAMES, panels

RESULTS = HERE.parent / "results"
OUTPUT = HERE / "numbers.tex"
TASKS = {"translation": "Translation", "qa": "QA", "math": "Math", "code": "Code"}
HEADS = {"full": "Full", "fr32": "FR32", "russian": "Russian", "python": "Python", "spanish": "Spanish"}
DRAFTERS = {"dspark": "DSpark", "dflash2": "DFlash2", "eagle3": "EAGLE-3"}
ROUTED = {"once": "Once", "round": "Adaptive-DSpark (Round)", "general": "Round (Full + FR32)", "specialists": "Round (8K)"}


def table_rows(summary):
    """Report each measurement once. Fixed and Fixed 8K are roles, not extra runs."""
    chosen = summary["selected"]
    fixed, fixed8 = chosen["fixed"], chosen["fixed8"]
    if fixed not in HEADS or fixed8 not in ("russian", "python", "spanish"):
        raise ValueError("Invalid fixed vocabulary selection")
    methods = summary["test"]["methods"]
    labels = {"ar": "Autoregressive (AR)", chosen["ngram"]: "n-gram"}
    labels.update({chosen[key]: name for key, name in DRAFTERS.items()})
    for key, name in HEADS.items():
        roles = [role for mode, role in ((fixed, "Fixed"), (fixed8, "Fixed 8K")) if mode == key]
        labels[key] = f"{name} ({', '.join(roles)})" if roles else name
    labels.update(ROUTED)
    if labels.keys() != methods.keys():
        raise ValueError("Table does not cover the test methods")
    return [(mode, label, methods[mode]) for mode, label in labels.items()]


def task_speedups(lfm):
    """The full vocabulary won LFM calibration and stays fixed for all four tasks."""
    return {name: tuple(lfm["families"][key][mode]["versus_ar"]
                        for mode in ("res-stock", "res-augmented"))
            for key, name in TASKS.items()}


def contrast(panel, candidate, reference):
    matches = [row for row in panel["contrasts"]
               if row["candidate"] == candidate and row["reference"] == reference]
    if len(matches) != 1:
        raise ValueError(f"Expected one paired estimate for {candidate} vs {reference}")
    return matches[0]


def validate(summary, model, selection):
    """Reject partial panels and a mixture of calibration and test artifacts."""
    policy = model["policy"]
    if (summary["selected"] != selection["selected"] or summary["policy"] != policy
            or policy["heads"] != list(HEADS) or policy["prices_ms"] != selection["prices_ms"]):
        raise ValueError("The reported calibration and the fitted router disagree")
    best = max(model["checkpoints"], key=lambda row: row["proxy_ratio"])
    if model["epoch"] != best["epoch"] or policy["lambda"] != best["rate"]:
        raise ValueError("The selected checkpoint does not match the fitted policy")
    chosen = summary["selected"]
    if set(summary["mixed"]["methods"]) != {"ar", chosen["fixed"], chosen["fixed8"], *ROUTED}:
        raise ValueError("Incomplete Mixed methods")
    for split, expected in (("test", 240), ("mixed", 24)):
        panel = summary[split]
        for mode, stats in panel["methods"].items():
            if stats["responses"] != expected or len(stats["tps_by_pass"]) != 2:
                raise ValueError(f"Missing test responses in {split}/{mode}")
            if not isclose(stats["tps"], stats["counted_tokens"] / stats["decode_s"]):
                raise ValueError(f"Wrong pooled TPS in {split}/{mode}")
        for group in (panel["methods"], *panel["families"].values()):
            for mode, row in group.items():
                ratio = row["tps"] / group["ar"]["tps"]
                if not isfinite(ratio) or ratio <= 0 or not isclose(ratio, row["versus_ar"]):
                    raise ValueError(f"Wrong AR reference in {split}/{mode}")


def number(value, digits=2):
    """Use a decimal comma in Russian prose, a point in English tables and plots."""
    if not isfinite(value):
        raise ValueError("Non-finite measurement")
    return f"{value:.{digits}f}".replace(".", ",")


def routing_example(test):
    """Summarize observed Qwen choices in the two passes."""
    route = test["routing"]["round"]

    def share(workload, head):
        counts = route["by_workload"][workload]
        return number(100 * counts.get(head, 0) / sum(counts.values()), 0)

    return {
        "switchedAnswers": route["switched_responses"],
        "pythonShare": share("humaneval-py", "python"),
    }


def tau(stats):
    """Pool verification rounds and include one target token per round."""
    return 1 + stats["accepted"] / stats["rounds"]


def round_ms(stats):
    return 1000 * stats["decode_s"] / stats["rounds"]


def table_line(mode, label, stats):
    # AR has no proposals. n-gram skips drafting on misses, but decode_s
    # includes those steps, so its round statistics are not comparable.
    if mode == "ar" or mode.startswith("ngram-"):
        draft = "--- & --- & --- & ---"
    else:
        # All LFM modes and all Qwen vocabulary controls use K4. The
        # external Qwen drafter names encode their calibrated limits.
        k = int(mode.split("-")[1]) if mode.partition("-")[0] in DRAFTERS else 4
        if not (0 < stats["rounds"] <= stats["proposed"] <= k * stats["rounds"]
                and 0 <= stats["accepted"] <= stats["proposed"]):
            raise ValueError(f"Inconsistent draft counts for {mode}")
        rate = 100 * stats["accepted"] / stats["proposed"]
        draft = rf"{k} & {rate:.2f}\% & {tau(stats):.2f} & {round_ms(stats):.2f}"
    pooled = f"{stats['tps']:.2f}"
    if mode in ("round", "res-augmented"):
        label = rf"\textbf{{{label}}}"
        pooled = rf"\textbf{{{pooled}}}"
    return rf"  {label} & {draft} & {pooled} & {stats['versus_ar']:.3f}$\times$\\"


def benchmark_line(name, benchmark, chosen):
    modes = (chosen["dspark"], chosen["dflash2"], chosen["ngram"], "round")
    rates = [benchmark["methods"][m]["tps"] for m in modes]
    best = max(rates)
    cells = [rf"\textbf{{{t:.2f}}}" if t == best else f"{t:.2f}" for t in rates]
    gain = benchmark["vs_dflash"]["delta_pct"]
    lengths = [f"{tau(benchmark['methods'][m]):.2f}" for m in (chosen["dflash2"], "round")]
    return "  " + " & ".join([name, str(benchmark["n"]), *cells, rf"{gain:+.2f}\%", *lengths]) + r"\\"


def render(summary, model, selection, subset=None):
    validate(summary, model, selection)
    if subset is not None:
        summary = dict(summary, test=subset)
    chosen = summary["selected"]
    test, mixed = summary["test"], summary["mixed"]
    methods = test["methods"]
    # Strongest measured off-the-shelf drafter, each using its calibration winner.
    best = max(DRAFTERS, key=lambda key: methods[chosen[key]]["tps"])
    structure = mixed["quality"]["round"]["mixed"]
    if structure["metric"] != "structure" or structure["n"] != 12:
        raise ValueError("Expected first-pass Mixed structure checks")
    values = {
        "trainExamples": f"{model['train_examples']:,}".replace(",", r"\,"),
        "calExamples": f"{model['calibration_examples']:,}".replace(",", r"\,"),
        "chosenEpoch": model["epoch"],
        "chosenLambda": number(model["policy"]["lambda"], 5),
        "fixedName": HEADS[chosen["fixed"]],
        "fixedSmallName": HEADS[chosen["fixed8"]],
        "ngramPair": ", ".join(str(int(v)) for v in chosen["ngram"].split("-")[1:]),
        "bestDrafter": DRAFTERS[best],
        "bestDrafterTPS": number(methods[chosen[best]]["tps"]),
        "ngramTPS": number(methods[chosen["ngram"]]["tps"]),
        "roundTPS": number(methods["round"]["tps"]),
        "fixedTPS": number(methods[chosen["fixed"]]["tps"]),
        "fixedVsFull": number(100 * (methods[chosen["fixed"]]["tps"] / methods["full"]["tps"] - 1)),
        "fullThreshold": number(model["policy"]["lambda"] * (
            model["policy"]["prices_ms"][0] - model["policy"]["prices_ms"][1]), 3),
        "roundSeconds": number(methods["round"]["mean_response_s"], 3),
        "fixedSeconds": number(methods[chosen["fixed"]]["mean_response_s"], 3),
        "mixedComplete": structure["value"],
        "mixedRoundTPS": number(mixed["methods"]["round"]["tps"]),
        "mixedOnceTPS": number(mixed["methods"]["once"]["tps"]),
        **routing_example(test),
    }
    for key, macro in (("dspark", "dsparkK"), ("dflash2", "dflashK"), ("eagle3", "eagleK")):
        values[macro] = int(chosen[key].removeprefix(key + "-"))

    pairs = {
        "vsFixed": contrast(test, "round", chosen["fixed"]),
        "vsOnce": contrast(test, "round", "once"),
        "vsGeneral": contrast(test, "round", "general"),
        "vsSmall": contrast(test, "specialists", chosen["fixed8"]),
        "vsAR": contrast(test, "round", "ar"),
        "vsNgram": contrast(test, "round", chosen["ngram"]),
        "vsStock": contrast(test, "round", chosen["dspark"]),
        "vsEagle": contrast(test, "round", chosen["eagle3"]),
        "vsDrafter": contrast(test, "round", chosen[best]),
        "mixedVsFixed": contrast(mixed, "round", chosen["fixed"]),
        "mixedVsOnce": contrast(mixed, "round", "once"),
        "fullVsStock": summary["calibration"]["full_vs_stock"],
    }
    if "benchmarks" in test:
        rows = []
        for name, benchmark in test["benchmarks"].items():
            rows.append(benchmark_line(name, benchmark, chosen))
            pairs["vsDFlash" + name.replace("-", "")] = benchmark["vs_dflash"]
        values["benchmarkRows"] = "%\n" + "\n".join(rows)
    for name, pair in pairs.items():
        low, high = pair["ci95_pct"]
        values[name] = number(pair["delta_pct"])
        values[name + "Low"] = number(low)
        values[name + "High"] = number(high)

    blocks = {"externalRows": [], "internalRows": [], "ablationRows": []}
    for mode, label, stats in table_rows(summary):
        if mode in ("full", "fr32", "round"):
            block = "internalRows"
        elif mode in HEADS or mode in ROUTED:
            block = "ablationRows"
        else:
            block = "externalRows"
        blocks[block].append(table_line(mode, label, stats))
    for block, lines in blocks.items():
        values[block] = "%\n" + "\n".join(lines)
    return "% Generated by paper/measure.py from recorded Qwen and LFM runs.\n" + commands(values)


def commands(values):
    return "".join(
        rf"\newcommand{{\{name}}}{{{value}}}" + "\n" for name, value in values.items())


def source():
    def read(path):
        return json.loads((RESULTS / path).read_bytes())
    summary = read("summary.json")
    test, lfm, _, lde, events, scores = panels(summary)
    chosen = summary["selected"]
    tex = render(summary, read("data/train/model.json"), read("data/calibrate/selection.json"), test)
    q, lm = test["methods"], lfm["methods"]
    pair = lfm["fixed"]
    extra = {
        "lfmRows": "%\n" + "\n".join(table_line(m, label, lm[m]) for m, label in LFM_NAMES.items()),
        "lfmTPS": number(lm["res-augmented"]["tps"]),
        "lfmVsFixed": number(pair["delta_pct"]),
        "lfmLow": number(pair["ci95_pct"][0]), "lfmHigh": number(pair["ci95_pct"][1]),
        "lfmVsAR": number((lm["res-augmented"]["versus_ar"]-1)*100),
        "lfmMathFull": number(lfm["families"]["math"]["res-stock"]["tps"]),
        "lfmMathRound": number(lfm["families"]["math"]["res-augmented"]["tps"]),
        "stockTPS": number(q[chosen["dspark"]]["tps"]),
        "arTPS": number(q["ar"]["tps"]),
        "qaNgram": number(test["families"]["qa"][chosen["ngram"]]["tps"]),
        "qaRound": number(test["families"]["qa"]["round"]["tps"]),
    }
    for name, mode in (("Stock", chosen["dspark"]), ("Full", "full"), ("Fixed", chosen["fixed"]),
                       ("Round", "round"), ("DFlash", chosen["dflash2"]), ("Eagle", chosen["eagle3"])):
        extra["ms"+name] = number(round_ms(q[mode]))
        extra["tau"+name] = number(tau(q[mode]))
    for name, mode in (("Full", "full"), ("DFlash", chosen["dflash2"])):
        extra["timeSaved"+name] = number(100 * (1 - round_ms(q["round"]) / round_ms(q[mode])))
    extra["tauKeptFull"] = number(100 * tau(q["round"]) / tau(q["full"]))
    extra["tauLossDFlash"] = number(100 * (1 - tau(q["round"]) / tau(q[chosen["dflash2"]])))
    extra["lfmTauLoss"] = number(100 * (1 - tau(lm["res-augmented"]) / tau(lm["res-stock"])))
    extra["lfmTimeSaved"] = number(100 * (1 - round_ms(lm["res-augmented"]) / round_ms(lm["res-stock"])))
    extra["eagleRate"] = number(100 * q[chosen["eagle3"]]["acceptance"])
    extra["humanEvalRate"] = number(100 * test["benchmarks"]["HumanEval"]["methods"]["round"]["acceptance"])
    for name, mode in (("Once", "once"), ("Round", "round")):
        extra["mixedTau"+name] = number(tau(summary["mixed"]["methods"][mode]))
    ratios = list(task_speedups(lfm).values())
    extra["chartLimit"] = max(1.5, ceil((max(map(max, ratios)) + .2) * 4) / 4)
    for name, series in zip(("fixedValues", "roundValues"), zip(*ratios)):
        # PGFPlots displays the supplied labels, avoiding a second rounding step.
        extra[name] = " ".join(f"({v:.9f},{4-i}) [{v:.3f}]" for i, v in enumerate(series))
    translations = lfm["families"]["translation"]
    rate = translations["res-augmented"]["tps"]
    extra.update(lfmTranslationTPS=number(rate),
                 lfmTranslationAR=number(100*(translations["res-augmented"]["versus_ar"]-1)),
                 lfmTranslationFixed=number(100*(rate/translations["res-stock"]["tps"]-1)),
                 lfmGermanRound=number(lde["res-augmented"]["tps"]),
                 lfmGermanFull=number(lde["res-stock"]["tps"]))
    example = []
    for name, price, score in zip(HEADS.values(), summary["policy"]["prices_ms"], scores):
        length = float(score) + price*summary["policy"]["lambda"] - 1
        if name == "Python":
            name = r"\textbf{Python}"
        example.append(rf"  {name} & {length:.3f} & {price:.3f} & {score:.3f}\\")
    extra["exampleRows"] = "%\n" + "\n".join(example)
    # One mark per decision, in chronological order. Group runs of identical heads.
    marks = []
    start = 0
    for i, event in enumerate(events, 1):
        if i == len(events) or events[i]["head"] != event["head"]:
            marks.append(rf"\spanRun{{{start}}}{{{i}}}{{{event['head']}}}")
            start = i
    extra["traceMarks"] = "%\n" + "\n".join(marks)
    return tex + commands(extra)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="Fail if the saved TeX differs from the results")
    args = parser.parse_args()
    try:
        generated = source()
    except (OSError, KeyError, ValueError) as error:
        parser.error(str(error))
    if args.check:
        if not OUTPUT.is_file() or OUTPUT.read_text(encoding="utf-8") != generated:
            parser.error("Stale paper/numbers.tex. Regenerate it with python3 paper/measure.py")
    else:
        OUTPUT.write_text(generated, encoding="utf-8")


if __name__ == "__main__":
    main()
