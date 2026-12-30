"""Recompute the retrospective Qwen comparison without changing the registered test."""
from collections import Counter

from .analyze import responses
from .comparisons import RESAMPLES, SEED, check_design, paired, resample, summarize_method, totals
from .design import BLOCKS, DSPARK_RESULTS, modes, read
from .engine import tps
from .publish import comparisons, performance, table


def split_test(rows, selected):
    """Validate all 120 prompts before removing the same direction in every cell."""
    check_design(rows, "test", selected)
    kept = {mode: [] for mode in modes("test", selected)}
    omitted = {mode: [] for mode in kept}
    for row in rows:
        group = omitted if row["id"].startswith("flores-es-de/") else kept
        group[row["mode"]].append(row)

    expected = Counter((rep, block) for rep in range(2) for block in range(BLOCKS["test"]))
    for mode, sample in omitted.items():
        if Counter((r["rep"], r["block"]) for r in sample) != expected:
            raise ValueError(f"Expected one Spanish-to-German translation per block and pass in {mode}")
    return kept, omitted


def report():
    selected = read(DSPARK_RESULTS / "locked.json")["selected"]
    rows, _ = responses(DSPARK_RESULTS / "data", "test")
    kept, omitted = split_test(rows, selected)
    methods = {m: summarize_method(sample, kept["ar"]) for m, sample in kept.items()}
    draws = resample(BLOCKS["test"])
    references = (selected["fixed"], selected["ngram"], "ar", selected["dspark"],
                  selected["dflash2"], selected["eagle3"], "once", "general")
    pairs = [("round", ref) for ref in references]
    pairs.extend([("specialists", selected["fixed8"]), ("fr32", "full")])
    contrasts = [paired(kept[a], kept[b], draws) for a, b in pairs]

    lines = [
        "# Adaptive-DSpark on Qwen3-1.7B · 108 prompts", "",
        "**Round** is Adaptive-DSpark. **Once** keeps the first router decision. "
        "This run supplies the DSpark controls for the paper. "
        "Table 3 compares both adaptive drafters in a [later joint run](../dflash2/measurements.md#paper-subset).", "",
        "We separated the 12 Spanish-to-German FLORES translations after reviewing the "
        "[original 120-prompt test](measurements.md). All XQuAD questions remain. Each method "
        "uses the same nine prompts per block, 12 blocks and two passes (216 responses). "
        "The [calibrated settings](locked.json) and the separate Mixed test are unchanged.", "",
        "Decode TPS pools output tokens after the first token of each response, including subsequent EOS, "
        "over server decode seconds. Response times include prompt processing and exclude startup and "
        "warm-up. The server handled one request at a time on an Apple M1 Pro.", "",
    ]
    lines += table(["Method", "TPS", "vs AR", "Pass 1", "Pass 2", "Mean s", "P95 s", "Sum s"],
                   performance(methods))
    lines += [
        "## Paired comparisons", "",
        f"The [bootstrap](../../evaluation/comparisons.py) uses {RESAMPLES:,} resamples of 12 whole blocks "
        f"(seed {SEED}), keeping both passes and all methods together. "
        "Intervals describe this subset and do not account for its selection. "
        "Wins count blocks with higher pooled TPS for the first method.", "",
    ]
    lines += table(["Comparison", "TPS change", "95% CI (%)", "Wins"], comparisons(contrasts))
    lines += [
        "## Questions about a passage", "",
        "Both language groups in XQuAD are unchanged. Each rate pools tokens and decode seconds "
        "across the two passes.", "",
    ]
    questions = []
    for label, prefix in (("Russian", "xquad-ru/"), ("German", "xquad-de/"), ("Both", "xquad-")):
        samples = [[r for r in kept[mode] if r["id"].startswith(prefix)]
                   for mode in ("ar", "round", selected["ngram"])]
        questions.append([label, len(samples[0]) // 2, *(f"{tps(s):.2f}" for s in samples)])
    lines += table(["XQuAD", "Prompts", "AR TPS", "Round TPS", "n-gram TPS"], questions)
    lines += [
        "## Where the difference comes from", "",
        "The two rows partition the original test. To recover the full rate for a method, divide "
        "the combined token count by its combined decode time. The experiment included no German "
        "vocabulary head, so it cannot isolate the effect of adding one.", "",
    ]
    times = []
    for label, group in (("Retained", kept), ("Spanish → German", omitted)):
        ids, seconds = totals(group["round"])
        ref_ids, ref_seconds = totals(group[selected["ngram"]])
        times.append([label, len(group["round"]), ids, f"{seconds:.3f}", ref_ids, f"{ref_seconds:.3f}",
                      f"{seconds - ref_seconds:+.3f}"])
    lines += table(["Prompts", "Responses per method", "Round IDs", "Round s", "n-gram IDs", "n-gram s",
                    "Round minus n-gram, s"], times)
    lines += ["Reproduce from the [recorded responses](data/test/responses.jsonl.gz) with "
              "`python3 -m evaluation.subset` from the repository root. See the [results overview](README.md).", ""]
    return "\n".join(lines)


if __name__ == "__main__":
    print(report(), end="")
