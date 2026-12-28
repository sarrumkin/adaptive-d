"""Build the paper's numeric TeX inputs from the audited Qwen3 results."""
import argparse
import json
from math import ceil, isclose, isfinite
from pathlib import Path

HERE = Path(__file__).resolve().parent
RESULTS = HERE.parent / "results"
OUTPUT = HERE / "numbers.tex"
TASKS = {"translation": "Translation", "qa": "QA", "math": "Math", "code": "Code"}
HEADS = {"full": "Full", "fr32": "FR32", "russian": "Russian", "python": "Python", "spanish": "Spanish"}
DRAFTERS = {"dspark": "DSpark", "dflash2": "DFlash2", "eagle3": "EAGLE-3"}
ROUTED = {"once": "Once", "round": "Round", "general": "Round (Full + FR32)", "specialists": "Round (8K)"}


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
        raise ValueError("Table 2 does not cover the test methods")
    return [(mode, label, methods[mode]) for mode, label in labels.items()]


def task_speedups(summary):
    """Read the fixed choice made on calibration, shared by every task."""
    fixed = summary["selected"]["fixed"]
    families = summary["test"]["families"]
    return {name: tuple(families[key][mode]["versus_ar"] for mode in (fixed, "round"))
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
    """Trace the two examples in the introduction to actual first- and second-pass decisions."""
    route = test["routing"]["round"]

    def share(workload, head):
        counts = route["by_workload"][workload]
        return number(100 * counts.get(head, 0) / sum(counts.values()), 0)

    return {
        "switchedAnswers": route["switched_responses"],
        "spanishShare": share("flores-ru-es", "spanish"),
        "pythonShare": share("humaneval-py", "python"),
        "acceptedCode": number(test["families"]["code"]["round"]["accepted_per_round"]),
        "acceptedTranslation": number(test["families"]["translation"]["round"]["accepted_per_round"]),
    }


def table_line(mode, label, stats):
    first, second = stats["tps_by_pass"]
    if mode == "round":
        label = rf"\textbf{{{label}}}"
    return (f"  {label} & {first:.2f} & {second:.2f} & {stats['tps']:.2f} & "
            rf"{stats['versus_ar']:.3f}$\times$\\")


def render(summary, model, selection):
    validate(summary, model, selection)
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
        "roundDifferences": methods["round"]["mismatched_pairs"],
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
        "vsDrafter": contrast(test, "round", chosen[best]),
        "mixedVsFixed": contrast(mixed, "round", chosen["fixed"]),
        "mixedVsOnce": contrast(mixed, "round", "once"),
        "fullVsStock": summary["calibration"]["full_vs_stock"],
    }
    for name, pair in pairs.items():
        low, high = pair["ci95_pct"]
        values[name] = number(pair["delta_pct"])
        values[name + "Low"] = number(low)
        values[name + "High"] = number(high)

    rows = [table_line(*row) for row in table_rows(summary)]
    values["externalRows"] = "%\n" + "\n".join(rows[:5])
    values["internalRows"] = "%\n" + "\n".join(rows[5:])
    ratios = list(task_speedups(summary).values())
    values["chartLimit"] = max(1.5, ceil((max(map(max, ratios)) + .2) * 4) / 4)
    for name, series in zip(("fixedValues", "roundValues"), zip(*ratios)):
        # PGFPlots displays the supplied labels, avoiding a second rounding step.
        values[name] = " ".join(f"({v:.9f},{4-i}) [{v:.3f}]" for i, v in enumerate(series))
    return "% Generated by paper/measure.py from results/summary.json and results/data/.\n" + "".join(
        rf"\newcommand{{\{name}}}{{{value}}}" + "\n" for name, value in values.items())


def source():
    def read(path):
        return json.loads((RESULTS / path).read_bytes())
    return render(read("summary.json"), read("data/train/model.json"), read("data/calibrate/selection.json"))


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
