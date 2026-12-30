"""Build the paper's numeric TeX inputs from the Qwen and LFM measurements."""
import argparse
import json
import sys
from math import isclose, isfinite
from pathlib import Path

HERE = Path(__file__).resolve().parent
if __package__ in (None, ""):
    sys.path.insert(0, str(HERE.parent))
from evaluation.design import DSPARK_RESULTS as RESULTS
from paper import avr
from paper.panels import LFM_NAMES, number, panels, round_ms, tau

OUTPUT = HERE / "numbers.tex"
HEADS = {"full": "Full", "fr32": "FR32", "russian": "Russian", "python": "Python", "spanish": "Spanish"}
DRAFTERS = {"dspark": "DSpark", "dflash2": "DFlash2", "eagle3": "EAGLE-3"}
ROUTED = {"once": "Route once", "round": "Adaptive-DSpark (AVR)",
          "general": "AVR (Full + FR32)", "specialists": "AVR (8K only)"}


def table_rows(summary):
    """Keep calibration roles separate from the vocabulary used for decoding."""
    chosen = summary["selected"]
    fixed, fixed8 = chosen["fixed"], chosen["fixed8"]
    if fixed not in HEADS or fixed8 not in ("russian", "python", "spanish"):
        raise ValueError("Invalid fixed vocabulary selection")
    methods = summary["test"]["methods"]
    labels = {"ar": "Autoregressive (AR)", chosen["ngram"]: "n-gram"}
    labels.update({chosen[key]: name + " (stock)" for key, name in DRAFTERS.items()})
    for key, name in HEADS.items():
        if key == "full":
            labels[key] = name
        else:
            vocab = name if key == "fr32" else name + " 8K"
            labels[key] = f"Pruned-Fixed ({vocab})"
    labels.update(ROUTED)
    if labels.keys() != methods.keys():
        raise ValueError("Table does not cover the test methods")
    return [(mode, label, methods[mode]) for mode, label in labels.items()]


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


def validate_draft_counts(mode, stats):
    if mode == "ar" or mode.startswith("ngram-"):
        return
    # The stock Qwen drafter names encode their calibrated limits. The LFM
    # methods and all vocabulary controls offer up to four draft tokens.
    k = int(mode.split("-")[1]) if mode.partition("-")[0] in DRAFTERS else 4
    if not (0 < stats["rounds"] <= stats["proposed"] <= k * stats["rounds"]
            and 0 <= stats["accepted"] <= stats["proposed"]):
        raise ValueError(f"Inconsistent draft counts for {mode}")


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
    for name, benchmark in test.get("benchmarks", {}).items():
        pairs["vsDFlash" + name.replace("-", "")] = benchmark["vs_dflash"]
    for name, pair in pairs.items():
        low, high = pair["ci95_pct"]
        values[name] = number(pair["delta_pct"])
        values[name + "Low"] = number(low)
        values[name + "High"] = number(high)

    for mode, _, stats in table_rows(summary):
        validate_draft_counts(mode, stats)
    return "% Generated by paper/measure.py from recorded Qwen and LFM runs.\n" + commands(values)


def commands(values):
    return "".join(
        rf"\newcommand{{\{name}}}{{{value}}}" + "\n" for name, value in values.items())


def source():
    def read(path):
        return json.loads((RESULTS / path).read_bytes())
    summary = read("summary.json")
    test, lfm, _, _, events, scores = panels(summary)
    chosen = summary["selected"]
    tex = render(summary, read("data/train/model.json"), read("data/calibrate/selection.json"), test)
    q, lm = test["methods"], lfm["methods"]
    if chosen["fixed"] != "fr32" or chosen["fixed8"] != "python":
        raise ValueError("Update the calibration references in the AVR comparison")
    for mode in LFM_NAMES:
        validate_draft_counts(mode, lm[mode])
    measured = avr.values(test, lfm)
    pair = lfm["fixed"]
    extra = {
        "qVsFull": number(100*(q["round"]["tps"]/q["full"]["tps"]-1)),
        "stockGap": number(100*(q[chosen["dflash2"]]["tps"]/q[chosen["dspark"]]["tps"]-1)),
        "lfmTPS": number(lm["res-augmented"]["tps"]),
        "lfmFullTPS": number(lm["res-stock"]["tps"]),
        "lfmVsStock": number(100*(lm["res-augmented"]["tps"]/lm["stock"]["tps"]-1)),
        "lfmVsFixed": number(pair["delta_pct"]),
        "lfmLow": number(pair["ci95_pct"][0]), "lfmHigh": number(pair["ci95_pct"][1]),
        "lfmVsAR": number((lm["res-augmented"]["versus_ar"]-1)*100),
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
    return tex + commands(extra) + commands(measured)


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
        print("OK: paper/numbers.tex matches the recorded measurements.")
    else:
        OUTPUT.write_text(generated, encoding="utf-8")


if __name__ == "__main__":
    main()
