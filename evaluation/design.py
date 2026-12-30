"""One definition of the workload, used to schedule runs and audit coverage offline."""
from collections import defaultdict
import hashlib
import json
from pathlib import Path
from zipfile import ZipFile

from .data import PROMPTS
from .engine import tps
from .traces import HEADS, ROUTED

ROOT = Path(__file__).resolve().parents[1]
# The original DSpark run supplies the calibration and Qwen controls used
# by both follow-up studies. Keep it separate from the joint measurements.
DSPARK_RESULTS = ROOT / "results/dspark"
DEV = tuple(PROMPTS["dev"])
FAMILIES = ("ngram", "dspark", "dflash2", "eagle3")
BLOCKS = {"train": 24, "cal": 6, "test": 12, "mixed": 12}
CAP = {"mixed": 512}


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def protocol_sha256(name):
    """Fingerprint the exact preregistration used for these runs, before translation."""
    with ZipFile(ROOT / "evaluation/protocols/originals.zip") as protocols:
        return hashlib.sha256(protocols.read(name)).hexdigest()


def read(path):
    return json.loads(path.read_bytes())


def save(path, data):
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + "\n")


def modes(stage, selected=None):
    if stage == "verify":
        return ["ar", "dspark-4", *HEADS, "teacher", "teacher-host", "ngram-2-4"]
    if stage == "teacher":
        return ["teacher"]
    if stage == "calibrate":
        grid = ["ar", "ngram-2-4", "ngram-3-6", "ngram-4-8"]
        for family, limit in zip(FAMILIES[1:], (8, 7, 7)):
            grid.extend(f"{family}-{k}" for k in range(1, limit + 1))
        return [*grid, *HEADS]
    if stage == "train":
        return [selected["fixed"], *ROUTED]
    if stage == "test":
        return ["ar", *(selected[f] for f in FAMILIES), *HEADS, *ROUTED]
    if stage == "mixed":
        return list(dict.fromkeys(["ar", selected["fixed"], selected["fixed8"], *ROUTED]))
    raise ValueError(f"Unknown experiment stage {stage}")


def schedule(stage, methods):
    """Yield split, pass, block and mode. Warm-up and dev rows never enter pooled TPS."""
    if stage == "verify":
        for mode in methods:
            yield "dev", 0, 0, mode
        return
    if stage == "train":
        yield "dev", 0, 0, "round"
    splits = {"teacher": ["train", "cal"], "calibrate": ["cal"], "train": ["cal"]}.get(stage, [stage])
    for split in splits:
        n = BLOCKS[split]
        for rep in range(2 if split in ("test", "mixed") else 1):
            for block in range(n):
                shift = block * len(methods) // n
                order = methods[shift:] + methods[:shift]
                for mode in reversed(order) if rep else order:
                    yield split, rep, block, mode


def size(split):
    return {"mixed": 1, "dev": len(DEV)}.get(split, 10)


def configuration(work, stage, sources):
    """Read only the calibration and training artifacts needed for this stage."""
    refs = {}
    selected = None
    if stage in ("train", "test", "mixed"):
        files = {"calibrate": ["selection.json"]}
        if stage == "train":
            files["teacher"] = ["train.npz", "cal.npz"]
        else:
            files["train"] = ["router.bin"]
        for key, names in files.items():
            parent = work / "runs" / sources[key]
            if read(parent / "provenance.json")["config"]["stage"] != key:
                raise ValueError(f"Expected {key} as parent")
            for name in names:
                refs[name] = dict(run=parent.name, sha256=sha(parent / name))
        selected = read(work / "runs" / sources["calibrate"] / "selection.json")["selected"]
    methods = modes(stage, selected)
    jobs = list(schedule(stage, methods))
    inputs = {f"{s}.json": sha(work / "inputs" / f"{s}.json")
              for s in sorted({s for s, *_ in jobs} - {"dev"})}
    count = sum(size(s) for s, *_ in jobs)
    return dict(stage=stage, modes=methods, inputs=inputs, dependencies=refs,
                panel_sha256=sha(work / "inputs/panel.tsv"), requests=count)


def select(rows):
    by_mode = defaultdict(list)
    for r in rows:
        by_mode[r["mode"]].append(r)
    grid = modes("calibrate")
    assert set(by_mode) == set(grid)
    ar = by_mode["ar"]
    assert len(ar) == 60
    scores = {}
    for method in grid:
        group = by_mode[method]
        assert [r["id"] for r in group] == [r["id"] for r in ar]
        timing = [r["timings"] for r in group]
        rounds = sum(t.get("draft_rounds", 0) for t in timing)
        ms = sum(t["predicted_ms"] for t in timing)
        scores[method] = dict(tps=tps(group), responses=len(group), rounds=rounds, ms=ms,
                              proposed=sum(t.get("draft_n", 0) for t in timing),
                              accepted=sum(t.get("draft_n_accepted", 0) for t in timing),
                              max_k=max(t.get("draft_max_actual", 0) for t in timing),
                              ms_per_round=ms / rounds if rounds else None,
                              token_mismatch=sum(a["tokens"] != b["tokens"] for a, b in zip(group, ar)),
                              stop_mismatch=sum(a["stop"] != b["stop"] for a, b in zip(group, ar)))
        if method != "ar":
            assert scores[method]["proposed"] > 0, method

    def winner(options):
        return max(options, key=lambda mode: scores[mode]["tps"])

    chosen = {f: winner([m for m in grid if m.startswith(f + "-")]) for f in FAMILIES}
    chosen.update(fixed=winner(HEADS), fixed8=winner(HEADS[2:]))
    # Pool equally wide heads by rounds, independently of their token coverage.
    shared = sum(scores[m]["ms"] for m in HEADS[2:]) / sum(scores[m]["rounds"] for m in HEADS[2:])
    prices = [scores[m]["ms_per_round"] for m in HEADS[:2]] + [shared] * 3
    return dict(scores=scores, selected=chosen, prices_ms=prices)
