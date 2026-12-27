"""Account for decoder cost on the archived panels. No trial is used for model selection."""
import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path

import numpy as np

from analyze import effects, resampling, same
from evidence import ROOT, check_replication, read, rows_for, totals, tps

DIR = ROOT / "diagnosis"
MASK = DIR / "eagle-mask.bin"
MAPPING_SHA = "6e6152de98a18d7b5fecc8da065afe1f85f51858fd57070c880bb24ac62adb8c"
MODES = ("ar", "dspark-3", "eagle3-1", "dflash2-4")


def verify_models(directory):
    """Prove that the two source maps and the GGUF projection address the same 32k IDs."""
    from gguf import GGUFReader
    from fetch import sha
    from stage import EAGLE_HASH
    name = "eagle3/model.safetensors"
    original, converted = directory / name, directory / "eagle3.gguf"
    assert sha(original) == read(ROOT / "models.json")[name]["sha256"]
    assert sha(converted) == EAGLE_HASH
    with original.open("rb") as f:
        header = json.loads(f.read(int.from_bytes(f.read(8), "little")))
        base = f.tell()

        def tensor(name, dtype):
            start, end = header[name]["data_offsets"]
            f.seek(base + start)
            return np.frombuffer(f.read(end - start), dtype=dtype)

        assert header["d2t"]["dtype"] == "I64" and header["t2d"]["dtype"] == "BOOL"
        ids = np.arange(32000) + tensor("d2t", "<i8")
        mask = tensor("t2d", "?")
    gguf = GGUFReader(str(converted))
    mapped = next(t.data for t in gguf.tensors if t.name == "d2t")
    assert mapped.dtype == np.dtype("<i8")
    np.testing.assert_array_equal(ids, mapped)
    np.testing.assert_array_equal(ids, np.flatnonzero(mask))
    return np.packbits(mask, bitorder="little").tobytes()


def unpack(blob):
    mask = np.unpackbits(np.frombuffer(blob, dtype=np.uint8), bitorder="little")
    assert len(mask) == 151936 and mask.sum() == 32000
    ids = np.flatnonzero(mask).astype("<i8")
    assert hashlib.sha256(ids.tobytes()).hexdigest() == MAPPING_SHA
    return mask


def paired(rows, baseline):
    by_key = {(r["rep"], r["id"]): r for r in baseline}
    keys = [(r["rep"], r["id"]) for r in rows]
    assert len(set(keys)) == len(keys) == len(by_key) == len(baseline) and set(keys) == set(by_key)
    return [by_key[key] for key in keys]


def measure(rows, baseline):
    refs = paired(rows, baseline)
    n, seconds = totals(rows)
    _, ar_seconds = totals(refs)
    ar_tps = tps(refs)
    rounds, proposed, accepted = (sum(r["timings"].get(k, 0) for r in rows)
                                  for k in ("draft_rounds", "draft_n", "draft_n_accepted"))
    result = dict(outputs=len(rows), tokens=n, seconds=seconds, tps=n/seconds,
                  seconds_vs_ar=seconds-ar_seconds, pct_vs_ar=100*(n/seconds/ar_tps-1),
                  id_diff=sum(a["tokens"] != b["tokens"] for a, b in zip(rows, refs)),
                  stop_diff=sum(a["stop"] != b["stop"] for a, b in zip(rows, refs)))
    if rounds:
        assert 0 <= accepted <= proposed and rounds <= proposed
        result.update(rounds=rounds, proposed=proposed, accepted=accepted,
                      accepted_pct=100*accepted/proposed, ms_per_round=1000*seconds/rounds,
                      tokens_per_round=n/rounds, required_per_round=ar_tps*seconds/rounds)
    return result


def group(seq, mask):
    modes = defaultdict(list)
    for r in seq:
        if r["mode"] in MODES:
            modes[r["mode"]].append(r)
    ar = modes["ar"]
    result = {mode: measure(modes[mode], ar) for mode in MODES}
    ids = [t for r in ar for t in r["tokens"][1:]]
    assert min(ids) >= 0 and max(ids) < len(mask)
    count = int(mask[ids].sum())
    result["eagle_coverage"] = dict(available=count, total=len(ids), pct=100*count/len(ids))
    return result


def panel(key, mask):
    rows = [r for r in rows_for(key) if r["mode"] in MODES]
    groups = {"all": rows, "without_translation": [r for r in rows if r["family"] != "translation"]}
    for family in ("translation", "code", "math", "qa"):
        groups[family] = [r for r in rows if r["family"] == family]
    for name in ("flores-en-ru", "flores-ru-es", "flores-es-de"):
        groups[name] = [r for r in rows if r["id"].startswith(name + "/")]
    stats = {name: group(seq, mask) for name, seq in groups.items()}
    clusters = None
    if key == "replication":
        clusters = {int(r["block"]): int(r["cluster"]) for r in check_replication()}
    draws = resampling(clusters)
    for name in ("all", "translation", "code", "without_translation"):
        samples = defaultdict(list)
        for r in groups[name]:
            unit = clusters[r["block"]] if clusters else r["block"]
            samples[r["mode"]].append(dict(r, block=unit))
        for mode in ("dspark-3", "eagle3-1"):
            obs = stats[name][mode]
            contrast = effects({k: samples[k] for k in ("ar", mode)}, draws, mode)["ar"]
            assert abs(contrast["effect_pct"] - obs["pct_vs_ar"]) < 1e-8
            obs.update(ci95_pct=contrast["ci95_pct"], wins=contrast["wins"], units=draws.shape[1])
            # Keep paired passes where the two decoders produced identical IDs and stops.
            pairs = zip(samples[mode], paired(samples[mode], samples["ar"]))
            exact = [(a, b) for a, b in pairs if same(a, b)]
            obs.update(exact_pairs=len(exact), exact_tps=tps([a for a, _ in exact]),
                       exact_ar_tps=tps([b for _, b in exact]))
    for mode in MODES:
        obs = stats["all"][mode]
        delta = sum(stats[f][mode]["seconds_vs_ar"] for f in ("qa", "translation", "code", "math"))
        assert abs(delta - obs["seconds_vs_ar"]) < 1e-8
        assert obs["outputs"] == {"test": 240, "replication": 600}[key]
    # At K1 a check can emit at most one token outside the draft vocabulary.
    # Allow one additional target-only step per request at the output limit.
    en_ru = stats["flores-en-ru"]
    e = en_ru["eagle3-1"]
    assert e["id_diff"] == e["stop_diff"] == 0 and e["rounds"] == e["proposed"]
    lower = e["tokens"] - en_ru["eagle_coverage"]["available"] - e["outputs"]
    assert 0 < lower <= e["rounds"]
    e["optimistic_tokens_per_check"] = e["tokens"]/lower
    return stats


def calibration():
    rows = rows_for("cal")
    grids = {}
    for family in ("all", "translation", "code", "qa", "math"):
        sub = [r for r in rows if family == "all" or r["family"] == family]
        ar = [r for r in sub if r["mode"] == "ar"]
        item = dict(outputs=len(ar), ar=tps(ar))
        for method, depths in (("dspark", 8), ("eagle3", 7), ("dflash2", 7)):
            item[method] = [tps([r for r in sub if r["mode"] == f"{method}-{k}"])
                            for k in range(1, depths+1)]
        grids[family] = item
    return grids


def summarize(blob=None):
    mask = unpack(MASK.read_bytes() if blob is None else blob)
    return dict(mapping_sha256=MAPPING_SHA, calibration_tps_by_k=calibration(),
                test=panel("test", mask), replication=panel("replication", mask))


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("Enable assertions for the mapping and pairing checks.")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models", type=Path, help="directory with the original checkpoint and converted GGUF")
    parser.add_argument("--out", type=Path, help="write the recalculation into a separate directory")
    args = parser.parse_args()
    blob = verify_models(args.models) if args.models else MASK.read_bytes()
    stats = summarize(blob)
    if args.out:
        args.out.mkdir(exist_ok=True, parents=True)
        (args.out / MASK.name).write_bytes(blob)
        (args.out / "summary.json").write_text(json.dumps(stats, indent=2) + "\n")
    else:
        assert MASK.read_bytes() == blob
        print("panel / workload", *MODES, "EAGLE-3 coverage", sep="\t")
        for key in ("test", "replication"):
            for name, result in stats[key].items():
                print(f"{key} / {name}", *(f"{result[m]['tps']:.2f}" for m in MODES),
                      f"{result['eagle_coverage']['pct']:.2f}%", sep="\t")
