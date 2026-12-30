"""Frozen comparisons. Names without a prefix always refer to the new DFlash2 heads."""
from collections import defaultdict

from evaluation.comparisons import draft_counts
from evaluation.design import BLOCKS, DEV, ROOT, protocol_sha256, read, sha
from evaluation.engine import tps
from evaluation.humaneval import panel as human
from evaluation.traces import HEADS, ROUTED, env_for
from src import QWEN_ARTIFACTS, QWEN_SRC
from src.qwen_routers import ROUTERS

MAGIC = ROUTERS["dflash2"].magic
POLICY = ROUTERS["dflash2"].directory
DSPARK = ROUTERS["dspark"].directory / "router.bin"
PROTOCOL = "dflash2.md"
STOCK = "dflash2-4"
OLD = "dspark_round"
CONTROLS = ("ar", "ngram-2-4", "dspark-3", STOCK, "eagle3-1")
PANELS = ("test", "mixed", "humaneval")
STAGES = {"pilot": ("verify", "pilot"), "learn": ("calibrate", "teacher", "train"),
          "main": ("test", "mixed"), "python": ("humaneval",)}


def methods(stage, selected=None):
    if stage == "verify":
        return ["ar", STOCK, *HEADS, "teacher", "teacher-host"]
    if stage == "pilot":
        return [STOCK, "full", "fr32", "python"]
    if stage == "calibrate":
        return ["ar", STOCK, *HEADS]
    if stage == "teacher":
        return ["teacher"]
    if stage == "train":
        # A pre-run workload estimate knows the count but not the calibration winner.
        fixed = selected["fixed"] if selected is not None else "fixed"
        return [STOCK, fixed, "shadow", "transfer", *ROUTED]
    if stage == "test":
        return [*CONTROLS, OLD, *HEADS, *ROUTED]
    if stage == "mixed":
        return list(dict.fromkeys(["ar", STOCK, selected["fixed"], selected["fixed8"], *ROUTED]))
    if stage == "humaneval":
        return list(dict.fromkeys([*CONTROLS, "fr32", "python", "once", "round", OLD, selected["fixed"]]))
    raise ValueError(stage)


def schedule(stage, selected=None):
    modes = methods(stage, selected)
    if stage == "verify":
        for mode in modes:
            yield "dev", 0, 0, mode
        return
    if stage == "train":
        yield "dev", 0, 0, "round"
    splits = {"teacher": ["train", "cal"], "pilot": ["cal"], "calibrate": ["cal"], "train": ["cal"]}
    for split in splits.get(stage, [stage]):
        n = 1 if stage == "pilot" else human.BLOCKS if split == "humaneval" else BLOCKS[split]
        for rep in range(2 if split in PANELS else 1):
            for block in range(n):
                shift = block * len(modes) // n
                order = modes[shift:] + modes[:shift]
                for mode in reversed(order) if rep else order:
                    yield split, rep, block, mode


def requests(stage, selected=None):
    sizes = {b: 0 for b in range(human.BLOCKS)}
    for row in human.index():
        sizes[int(row["block"])] += 1
    return sum({"humaneval": sizes.get(b), "dev": len(DEV), "mixed": 1}.get(split, 10)
               for split, _, b, _ in schedule(stage, selected))


def select(rows):
    by = defaultdict(list)
    for row in rows:
        by[row["mode"]].append(row)
    assert set(by) == set(methods("calibrate")) and len(by["ar"]) == 60
    scores = {}
    for mode, group in by.items():
        assert [r["id"] for r in group] == [r["id"] for r in by["ar"]]
        n, proposed, accepted = draft_counts(group)
        ms = sum(r["timings"]["predicted_ms"] for r in group)
        scores[mode] = dict(tps=tps(group), responses=len(group), rounds=n, ms=ms,
                            proposed=proposed, accepted=accepted, ms_per_round=ms/n if n else None,
                            token_mismatch=sum(r["tokens"] != a["tokens"] for r, a in zip(group, by["ar"])),
                            stop_mismatch=sum(r["stop"] != a["stop"] for r, a in zip(group, by["ar"])))

    def winner(options):
        return max(options, key=lambda mode: scores[mode]["tps"])

    chosen = dict(fixed=winner(HEADS), compact=winner(HEADS[1:]), fixed8=winner(HEADS[2:]))
    shared = sum(scores[h]["ms"] for h in HEADS[2:]) / sum(scores[h]["rounds"] for h in HEADS[2:])
    prices = [scores[h]["ms_per_round"] for h in HEADS[:2]] + [shared] * 3
    return dict(scores=scores, selected=chosen, prices_ms=prices)


def runtime(work, out, tag, model, stage, split, mode):
    """Reuse the DSpark request/trace checks, with explicit drafter and policy identity."""
    path = out / (tag + ".events")
    if mode == OLD:
        return "dspark-4", "round", env_for(work, "round", path, DSPARK), path
    if mode in CONTROLS:
        if stage == "verify" and mode == STOCK:
            return mode, mode, {"QROUTER_AUDIT": "1", "QROUTER_EVENTS": str(path)}, path
        return mode, mode, {}, None
    actual = {"teacher-host": "teacher", "transfer": "round"}.get(mode, mode)
    if mode == "shadow":
        actual = model["fixed"]
    if actual not in (*HEADS, *ROUTED, "teacher"):
        raise ValueError(f"Unknown DFlash2 mode {mode}")
    policy = model.get("transfer" if mode == "transfer" else "weights")
    hidden = actual == "teacher" or (split == "dev" and actual == "round")
    env = env_for(work, actual, path, policy, states=hidden)
    if mode == "shadow":
        env.update(QROUTER_SHADOW="1", QROUTER_WEIGHTS=str(policy))
    if mode == "teacher-host":
        env["LLAMA_DFLASH_DEV"] = "0"
    if mode == "teacher" and split in ("dev", "cal"):
        env["QROUTER_LATTICE"] = str(path.with_suffix(".lattice"))
        if split == "dev":
            env["QROUTER_LOGITS"] = str(path.with_suffix(".logits"))
            env["QROUTER_PROFILE"] = str(path.with_suffix(".profile"))
    return STOCK, actual, env, path


def sources():
    files = [QWEN_SRC / "build.sh", *sorted((QWEN_SRC / "patches").glob("*.patch")),
             *sorted((QWEN_SRC / "router").glob("qrouter*")), QWEN_SRC / "dflash2/qrouter-dflash2.h"]
    return {str(p.relative_to(ROOT)): sha(p) for p in files if p.is_file()}


def fixed_lock(model, selection):
    chosen = selection["selected"]
    return dict(protocol_sha256=protocol_sha256(PROTOCOL), engine_sources=sources(), drafter=STOCK,
                k=4, verification="l4", top_k=16, selector_rank=256, slots=1, seed=42,
                inputs=read(ROOT / "evaluation/data/manifest.json")["inputs"],
                humaneval_sha256=sha(human.INDEX), dspark_sha256=sha(DSPARK),
                vocabularies_sha256=sha(QWEN_ARTIFACTS / "vocabularies/manifest.json"),
                selected=chosen, weights_sha256=model["weights_sha256"], epoch=model["epoch"],
                policy=model["policy"], magic=MAGIC.decode(),
                panels={s: dict(modes=methods(s, chosen), requests=requests(s, chosen)) for s in PANELS})
