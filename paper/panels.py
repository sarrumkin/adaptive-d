"""Reproduce the two retrospective subsets without changing the registered experiments."""
from collections import Counter, defaultdict
import gzip
import hashlib
import io
import json
from math import isfinite
from pathlib import Path
import subprocess
import tarfile
import zipfile

import numpy as np

from evaluation.analyze import responses, rounds_for
from evaluation.comparisons import key, paired, resample, summarize_method
from evaluation.design import DSPARK_RESULTS
from evaluation.evidence import check_rows, panel_index
from evaluation.traces import EVENT, vocabulary_ids
from src import QWEN_ARTIFACTS

HERE = Path(__file__).resolve().parent
DATA = DSPARK_RESULTS / "data"
LFM = HERE / "evidence/lfm-main.jsonl.gz"
ARCHIVE = ("1fa0d98eaf54c9e604b785e68e487557640c06c0:experiments/adaptive-dspark/"
           "benchmarks/block-head-routing/live-policy/data/orx/test/evidence.tar.gz")
LFM_NAMES = {"ar": "Autoregressive (AR)", "stock": "DSpark (stock)",
             "fr32": "Pruned-Fixed (FR32, native)", "res-stock": "Full",
             "res-augmented": "Adaptive-DSpark (AVR)"}
BENCHMARKS = {"HumanEval": ("humaneval-py/", 1), "MultiPL-E": ("multiple-js/", 1),
              "MGSM": ("mgsm-", 3), "XQuAD": ("xquad-", 2)}


def export_lfm():
    """Only needed to rebuild the portable extract from research-archive."""
    raw = subprocess.check_output(["git", "show", ARCHIVE], cwd=HERE)
    if hashlib.sha256(raw).hexdigest() != "c677833c37155b6ba9e40caa28d81dd6a50771dabbc23d31ae5a13c48f87cdfc":
        raise ValueError("Unexpected LFM benchmark archive")
    lines = []
    with tarfile.open(fileobj=io.BytesIO(raw)) as archive:
        for member in archive:
            if not member.name.endswith(".jsonl"):
                continue
            for position, r in enumerate(map(json.loads, archive.extractfile(member))):
                if r["panel"] != "public" or r["concurrent"] != 1 or r["submitted"] != 1:
                    raise ValueError("Unexpected LFM workload")
                row = {k: r[k] for k in ("mode", "block", "id", "tokens", "stop")}
                t = r["timings"]
                timings = {k: t[k] for k in ("predicted_ms", "predicted_n")}
                if r["mode"] != "ar":
                    # The LFM server calls Qwen's draft_rounds counter draft_cycles.
                    timings.update(draft_rounds=t["draft_cycles"], draft_n=t["draft_n"],
                                   draft_n_accepted=t["draft_n_accepted"])
                row.update(rep=r["repetition"], position=position, wall_s=r["seconds"],
                           timings=timings)
                lines.append(json.dumps(row, separators=(",", ":")) + "\n")
    if len(lines) != 1200:
        raise ValueError("Incomplete LFM extract")
    # Keep the header independent of the host OS, clock and export path.
    # The paper publishes a digest of the compressed file.
    buffer = io.BytesIO()
    with gzip.GzipFile(fileobj=buffer, mode="wb", compresslevel=9, mtime=0) as stream:
        stream.write("".join(lines).encode())
    LFM.write_bytes(buffer.getvalue())


def german(row):
    return row["id"].lower().startswith("flores-es-de/")


def groups(rows):
    by_method = defaultdict(list)
    for row in rows:
        by_method[row["mode"]].append(row)
    return by_method


def summaries(group, ar="ar"):
    return {m: summarize_method(g, group[ar]) for m, g in group.items()}


def number(value, digits=2):
    if not isfinite(value):
        raise ValueError("Non-finite measurement")
    return f"{value:.{digits}f}"


def tau(stats):
    """Pool verification rounds and include one target token per round."""
    return 1 + stats["accepted"] / stats["rounds"]


def round_ms(stats):
    return 1000 * stats["decode_s"] / stats["rounds"]


def benchmark_results(main, selected, draws):
    """Keep translated versions of each source item and both passes in the same block."""
    results = {}
    for name, (prefix, items) in BENCHMARKS.items():
        sample = {mode: [r for r in rows if r["id"].startswith(prefix)]
                  for mode, rows in main.items()}
        expected = Counter({(rep, b): items for rep in range(2) for b in range(draws.shape[1])})
        if Counter((r["rep"], r["block"]) for r in sample["ar"]) != expected:
            raise ValueError(f"Incomplete paired benchmark: {name}")
        results[name] = dict(n=len({r["id"] for r in sample["ar"]}), methods=summaries(sample),
                             vs_dflash=paired(sample["round"], sample[selected["dflash2"]], draws))
    return results


def split_panel(rows, modes):
    """Preserve both passes, retaining even the generations that diverge from AR."""
    grouped = groups(rows)
    if set(grouped) != set(modes):
        raise ValueError("Missing or unexpected methods")
    expected = {(rep, b, excluded): 1 if excluded else 9
                for rep in range(2) for b in range(12) for excluded in (False, True)}
    reference = {(r["block"], r["id"]) for r in grouped["ar"] if r["rep"] == 0}
    if len(reference) != 120 or len({i for _, i in reference}) != 120:
        raise ValueError("Unpaired or repeated prompts in the AR reference")
    for mode, sample in grouped.items():
        if (Counter((r["rep"], r["block"], german(r)) for r in sample) != expected or
                any({(r["block"], r["id"]) for r in sample if r["rep"] == rep} != reference
                    for rep in (0, 1))):
            raise ValueError(f"Unpaired blocks in {mode}")
        if any(len(r["tokens"]) != r["timings"]["predicted_n"] for r in sample):
            raise ValueError("Inconsistent output length")
    return groups(r for r in rows if not german(r)), summaries(groups(r for r in rows if german(r)))


def panels(summary):
    q, servers = responses(DATA, "test")
    check_rows(q, "test", summary["selected"], panel_index(DATA))
    main, de = split_panel(q, summary["test"]["methods"])
    draws = resample(12)
    contrasts = [paired(main[c["candidate"]], main[c["reference"]], draws)
                 for c in summary["test"]["contrasts"]]
    families = {}
    for family in summary["test"]["families"]:
        stats = summaries(groups(r for r in q if r["family"] == family and not german(r)))
        for s in stats.values():
            s["accepted_per_round"] = s["accepted"] / s["rounds"] if s["rounds"] else None
        families[family] = stats

    vocab = vocabulary_ids(QWEN_ARTIFACTS)
    decisions = defaultdict(list)
    by_workload = defaultdict(Counter)
    for r, e in rounds_for(DATA, "test", [r for r in q if r["mode"] == "round"],
                           servers, vocab, summary["policy"]):
        if not german(r):
            decisions[r["rep"], r["id"]].append(e["head"])
            by_workload[r["id"].split("/")[0]][e["head"]] += 1
    route = dict(by_workload=by_workload, switched_responses=sum(len(set(s)) > 1 for s in decisions.values()))
    test = dict(methods=summaries(main), inputs=sorted(map(key, main["ar"])),
                families=families, contrasts=contrasts, routing={"round": route},
                benchmarks=benchmark_results(main, summary["selected"], draws))

    with gzip.open(LFM) as stream:
        lfm = list(map(json.loads, stream))
    lm, lde = split_panel(lfm, LFM_NAMES)
    prefixes = {"translation": ("FLORES-",), "qa": ("XQuAD-",), "math": ("MGSM-",),
                "code": ("HumanEval-", "MultiPL-E-")}
    lfamilies = {}
    for family, ids in prefixes.items():
        subset = {mode: [r for r in rows if r["id"].startswith(ids)] for mode, rows in lm.items()}
        lfamilies[family] = summaries(subset)
    if sum(f["ar"]["responses"] for f in lfamilies.values()) != len(lm["ar"]):
        raise ValueError("Unclassified LFM task")
    ltest = dict(methods=summaries(lm), families=lfamilies,
                 fixed=paired(lm["res-augmented"], lm["res-stock"], draws))
    mixed, servers = responses(DATA, "mixed")
    sample = [r for r in mixed if r["mode"] == "round" and r["rep"] == r["block"] == 0]
    if len(sample) != 1 or sample[0]["id"] != "mixed-ru/count_restarts":
        raise ValueError("Mixed example has changed")
    events = [e for _, e in rounds_for(DATA, "mixed", sample, servers, vocab, summary["policy"])]
    with zipfile.ZipFile(DATA / "mixed/rounds.zip") as archive:
        trace = np.frombuffer(archive.read(sample[0]["tag"] + ".events"), dtype=EVENT)
        scores = trace[trace["request"] == 1][65]["score"]
    if len(events) != 196 or events[65]["head"] != "python" or events[65]["accepted"] != 4:
        raise ValueError("Check the Mixed decision discussed in the paper")
    return test, ltest, de, lde, events, scores


if __name__ == "__main__":
    export_lfm()
