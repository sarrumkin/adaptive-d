"""Recompute the paper's DFlash2 transfer and HumanEval comparisons offline."""
import gzip
import json

from evaluation.comparisons import key, paired, resample
from evaluation.design import ROOT, read
from evaluation.dflash2.replay import check_matrix
from evaluation.engine import tps
from evaluation.humaneval import panel as human
from evaluation.humaneval.analyze import check_design
from evaluation.humaneval.design import METHODS
from evaluation.humaneval.replication import LFM_METHODS
from paper.panels import german, groups, number, round_ms, summaries, tau

HUMAN = ROOT / "results/humaneval"
DFLASH = ROOT / "results/dflash2/data"
RUNS = {"qwen": HUMAN / "qwen", "lfm": HUMAN / "lfm",
        "test": DFLASH / "test", "mixed": DFLASH / "mixed", "humaneval": DFLASH / "humaneval"}
LFM_INDEX = HUMAN / "lfm/lfm-panel.json"
LFM_MODES = {"ar": "Ar", "stock": "Ds", "res-stock": "Full", "fr32": "Fixed", "res-augmented": "Ads"}

# Round, Once and the fixed heads refer to the drafter whose router was fitted.
# DFlash2 test and HumanEval also remeasure Adaptive-DSpark as dspark_round.
QWEN_ROWS = {
    "Ar": "Autoregressive (AR)", "Ngram": "n-gram", "Eagle": "EAGLE-3",
    "Ds": "DSpark", "Df": "DFlash2",
    "DsFixed": "DSpark + FR32", "Fixed": "DFlash2 + FR32",
    "Adf": "Adaptive-DFlash2", "Ads": "Adaptive-DSpark",
}
LFM_ROWS = {
    "Ar": "Autoregressive (AR)", "Ngram": "n-gram", "Ds": "DSpark",
    "Fixed": "DSpark + FR32", "Ads": "Adaptive-DSpark",
}
NAMES = {
    "ar": "Ar", "ngram-2-4": "Ngram", "dspark-3": "Ds", "dspark-4": "Ds",
    "dflash2-4": "Df", "eagle3-1": "Eagle", "dspark_round": "Ads", "full": "Full",
    "fr32": "Fixed", "python": "Python", "once": "Once", "general": "General",
    "specialists": "Specialists", "russian": "Russian", "spanish": "Spanish",
}


def load(name):
    """Match both passes of each method to the exact input index before filtering."""
    folder = RUNS[name]
    with gzip.open(folder / "responses.jsonl.gz") as stream:
        rows = list(map(json.loads, stream))
    if name in ("qwen", "lfm"):
        index = human.index() if name == "qwen" else read(LFM_INDEX)
        check_design(rows, METHODS if name == "qwen" else LFM_METHODS, index)
        adaptive = "Ads"
    else:
        check_matrix(rows, name, read(folder / "stage.json")["selected"])
        index = human.index() if name == "humaneval" else None
        adaptive = "Adf"
    modes = dict(NAMES, round=adaptive)
    return {modes[k]: sample for k, sample in groups(rows).items()}, index


def human_sample(methods, index, unseen=False):
    panel = "unseen" if unseen else "heldout"
    ids = {r["id"] for r in index if human.in_panel(r["history"], panel)}
    return {k: [r for r in rows if r["id"] in ids] for k, rows in methods.items()}


def table(labels, stats):
    """Use each run's own AR denominator."""
    fastest = max((mode for mode in labels if mode != "DsFixed"), key=lambda m: stats[m]["tps"])
    lines = []
    for mode, label in labels.items():
        s = stats[mode]
        tps = number(s["tps"])
        if mode == fastest:
            tps = rf"\textbf{{{tps}}}"
        if mode in ("Adf", "Ads"):
            label = rf"\textbf{{{label}}}"
            if mode == "Adf" or "Adf" not in labels:
                lines.append(r"\midrule")
        length = "---" if mode in ("Ar", "Ngram") else number(tau(s))
        speed = rf"{s['versus_ar']:.3f}$\times$"
        lines.append(rf"  {label} & {tps} & {speed} & {length}\\")
    return "%\n" + "\n".join(lines)


def qwen_table(stats, ar, dspark_fixed, dspark_inputs):
    """Check that the separately measured DSpark control used the same inputs and passes."""
    if sorted(map(key, ar)) != dspark_inputs:
        raise ValueError("Qwen runs use different prompts or passes")
    return table(QWEN_ROWS, dict(stats, DsFixed=dspark_fixed))


def report(prefix, methods, comparisons, *, stats=None, speeds=(), neural=()):
    if stats is None and (speeds or neural):
        stats = summaries(methods, ar="Ar")
    out = {prefix + mode + "TPS": number(stats[mode]["tps"]) for mode in speeds}
    for mode in neural:
        key = prefix + mode
        out[key + "Speed"] = number(stats[mode]["versus_ar"])
        out[key + "Tau"] = number(tau(stats[mode]))
        out[key + "Ms"] = number(round_ms(stats[mode]))
        out[key + "Mismatches"] = str(stats[mode]["mismatched_pairs"])
    draws = resample(len({r["block"] for r in methods["Ar"]}))
    for candidate, refs in comparisons.items():
        for ref in refs:
            pair = paired(methods[candidate], methods[ref], draws)
            key = prefix + candidate + "Vs" + ref
            out[key] = number(pair["delta_pct"])
            out[key + "Low"], out[key + "High"] = map(number, pair["ci95_pct"])
    return out


def decoding_example(stats):
    """Compare the time spent producing the same output in the joint Qwen run."""
    if any(stats[k]["mismatched_pairs"] for k in ("Ar", "Df", "Adf", "Ads")):
        raise ValueError("The decoding-time example requires identical outputs")
    stock, adaptive = stats["Df"], stats["Adf"]
    return {
        "avDOutputTokens": f"{stock['counted_tokens']:,}".replace(",", r"\,"),
        "avDExtraRounds": str(adaptive["rounds"] - stock["rounds"]),
        "avDSecondsSaved": number(stock["decode_s"] - adaptive["decode_s"]),
        **{"avD" + key + "Seconds": number(stats[key]["decode_s"])
           for key in ("Df", "Adf", "Ads")},
    }


def values(qwen, lfm) -> dict[str, str]:
    test, _ = load("test")
    selected = {k: [r for r in rows if not german(r)] for k, rows in test.items()}
    stats = summaries(selected, ar="Ar")
    out = report("avD", selected, {
        "Adf": ("Fixed", "Full", "Df", "Once", "General"),
        "Specialists": ("Python",), "Ads": ("Ds", "Adf", "Df", "Ar", "Eagle", "Ngram"),
    }, stats=stats, speeds=("Ar", "Ngram", "Eagle", "Ds", "Df", "Ads", "Adf", "Full", "Fixed", "Once"),
       neural=("Ads", "Adf", "Ds", "Df"))
    out.update(decoding_example(stats))
    out.update(report("avAll", test, {"Adf": ("Fixed",)}))
    out["avQwenRows"] = qwen_table(stats, selected["Ar"], qwen["methods"]["fr32"], qwen["inputs"])
    out["avLfmRows"] = table({m: label for m, label in LFM_ROWS.items() if m != "Ngram"},
                             {LFM_MODES[k]: s for k, s in lfm["methods"].items()})
    mixed, _ = load("mixed")
    out.update(report("avMixed", mixed, {"Adf": ("Once",)}))

    controls = ("Fixed", "Python", "Once")
    human_qwen, qwen_index = load("qwen")
    human_joint, joint_index = load("humaneval")
    control = summaries(human_qwen, ar="Ar")
    joint = summaries(human_joint, ar="Ar")
    out["avQwenHumanRows"] = qwen_table(joint, human_joint["Ar"], control["Fixed"],
                                        sorted(map(key, human_qwen["Ar"])))
    for name, prefix, methods, index in (
            ("qwen", "avQ", human_qwen, qwen_index), ("lfm", "avL", *load("lfm")),
            ("humaneval", "avH", human_joint, joint_index)):
        sample = human_sample(methods, index)
        if name == "humaneval":
            out.update(report("avHAll", methods, {"Ads": ("Df", "Adf"), "Adf": ("Df",)},
                              stats=joint, speeds=("Ads", "Adf", "Df"), neural=("Ads", "Adf")))
            out.update(report(prefix, sample, {"Ads": ("Df", "Adf", "Ar"), "Adf": ("Df", "Ar", *controls)},
                              speeds=("Ads", "Adf", "Df"), neural=("Ads", "Adf", "Df")))
        else:
            if name == "lfm":
                stats = summaries(methods, ar="Ar")
                out["avLfmHumanRows"] = table(LFM_ROWS, stats)
                out.update(report("avLAll", methods, {"Ads": ("Fixed",)},
                                  stats=stats, speeds=("Ads", "Fixed"), neural=("Ads",)))
            refs = (*controls, "Full" if name == "lfm" else "Df")
            out.update(report(prefix, sample, {"Ads": refs}, speeds=("Ads", *refs), neural=("Ads",)))
        out[prefix + "Mismatches"] = out[prefix + "AdsMismatches"]
        if name == "qwen":
            out["avQAllAdsTPS"] = number(control["Ads"]["tps"])
        out[prefix + "UnseenAdsTPS"] = number(tps(human_sample(methods, index, True)["Ads"]))
    return out
