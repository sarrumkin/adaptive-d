"""Recompute the preregistered SetFit gate from six ORX predictions and latency traces."""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np

from rules import LABELS

HERE = Path(__file__).resolve().parent
MODES = ("rules", "frozen", "setfit", "legacy-rules", "s1", "nli")
COARSE = ("code", "math", "other")


def coarse(action):
    return action if action in ("code", "math") else "other"


def confusion(rows, labels, collapse=False):
    matrix = np.zeros((len(labels), len(labels)), dtype=int)
    for row in rows:
        gold, pred = row["action"], row["pred"]
        if collapse:
            gold, pred = coarse(gold), coarse(pred)
        matrix[labels.index(gold), labels.index(pred)] += 1
    return matrix


def f1(matrix):
    diagonal = np.diagonal(matrix, axis1=-2, axis2=-1)
    denominator = matrix.sum(axis=-1) + matrix.sum(axis=-2)
    return np.divide(2 * diagonal, denominator,
                     out=np.zeros_like(diagonal, dtype=float), where=denominator>0).mean(axis=-1)


def metrics(rows, labels, collapse=False):
    matrix = confusion(rows, labels, collapse)
    return dict(n=len(rows), accuracy=float(np.trace(matrix)/len(rows)), macro_f1=float(f1(matrix)),
                labels=list(labels), confusion=matrix.tolist())


def read_inputs():
    manifest = json.loads((HERE / "manifest.json").read_text())
    inputs = {}
    groups = {}
    for split in ("dev", "test", "boundary", "public"):
        path = HERE / (split + ".json")
        assert hashlib.sha256(path.read_bytes()).hexdigest() == manifest["sha256"][split]
        for row in json.loads(path.read_bytes()):
            inputs[row["id"]] = dict(split=split, **{k:v for k,v in row.items() if k != "prompt"})
        groups[split] = sorted({row["group"] for row in inputs.values() if row["split"] == split})
    assert len(inputs) == 324 and len(groups["test"]) == 12
    return inputs,groups


def summarize(evidence_dir):
    inputs, groups = read_inputs()
    window = json.loads((HERE / "token-lengths.json").read_bytes())["splits"]
    by_mode = {}
    paired = {}
    for mode in MODES:
        folder = evidence_dir / mode
        rows = json.loads((folder/"predictions.json").read_bytes())
        timing = json.loads((folder/"latency.json").read_bytes())
        observed = json.loads((folder/"summary.json").read_bytes())
        configuration = json.loads((folder/"environment.json").read_bytes())
        assert configuration["mode"] == mode and configuration["hardware"] == "Apple M1 Pro"
        assert len(rows) == len(inputs) and {r["id"] for r in rows} == set(inputs)
        for row in rows:
            assert all(row[k] == v for k,v in inputs[row["id"]].items())
        panels = {p:[r for r in rows if r["split"] == p] for p in groups}
        public = panels["public"]
        assert set(timing) == {r["id"] for r in public}
        assert all(len(seq)==3 and np.isfinite(seq).all() and min(seq)>0 for seq in timing.values())
        times = np.array([np.median(timing[r["id"]]) for r in public])
        stats = dict(public=metrics(public, COARSE, True),
                     closed_coarse=metrics(panels["test"],COARSE,True),
                     p50_ms=float(np.percentile(times,50)),p95_ms=float(np.percentile(times,95)))
        assert np.isclose(stats["public"]["macro_f1"],observed["public_f1"])
        assert np.isclose(stats["p95_ms"],observed["p95_ms"])
        if mode in MODES[:3]:
            for split in ("dev", "test"):
                stats[split] = metrics(panels[split], LABELS)
            assert np.isclose(stats["test"]["macro_f1"],observed["macro_f1"])
            closed = panels["test"]
            stats["by_language"] = {lang:metrics([r for r in closed if r["language"]==lang],LABELS)
                                    for lang in ("en","es","ru")}
            paired[mode] = np.stack([confusion([r for r in closed if r["group"]==g],LABELS)
                                     for g in groups["test"]])
            eligible = [r for r in panels["boundary"] if r["expected"] != "stock"]
            unseen = [r for r in panels["boundary"] if r["expected"] == "stock"]
            assert len(eligible) == len(unseen) == 12
            stats["boundary"] = dict(unsupported_assignments=sum(r["head"]!="stock" for r in unseen),
                                     correct_supported=sum(r["head"]==r["expected"] for r in eligible),
                                     mistakes=[r["id"] for r in panels["boundary"] if r["head"]!=r["expected"]])
            if mode != "rules":
                truncation = {}
                for split,panel in panels.items():
                    cut = [r for r in panel if r["tokens_before_truncation"] > 128]
                    assert {r["id"]:r["tokens_before_truncation"] for r in cut} == window[split]["over_128"]
                    truncation[split] = dict(n=len(cut), ids=[r["id"] for r in cut],
                        action_errors=[r["id"] for r in cut if r["action"] != r["pred"]])
                stats["truncated_inputs"] = truncation
        by_mode[mode] = stats
    draws = np.random.default_rng(41205).integers(0,12,(20000,12))
    bootstrap = {m:f1(counts[draws].sum(axis=1)) for m,counts in paired.items()}
    contrasts = {}
    for control in ("rules","frozen"):
        diff = bootstrap["setfit"] - bootstrap[control]
        contrasts[control] = dict(difference=by_mode["setfit"]["test"]["macro_f1"]-
                                  by_mode[control]["test"]["macro_f1"],
                                  ci95=np.quantile(diff,[.025,.975]).tolist())
    st = by_mode["setfit"]
    contrast = contrasts["rules"]
    boundary = st["boundary"]
    external_difference = st["public"]["macro_f1"] - by_mode["legacy-rules"]["public"]["macro_f1"]
    gate = dict(closed_gain=contrast["difference"] >= .05, lower_ci_above_zero=contrast["ci95"][0]>0,
                public_transfer=external_difference >= -.02, false_assignments=boundary["unsupported_assignments"]==0,
                supported=boundary["correct_supported"]>=9, latency=st["p95_ms"]<=50)
    return dict(modes=by_mode,setfit_minus=contrasts,external_difference=external_difference,
                bootstrap=dict(unit="story",n=12,draws=20000,seed=41205),
                gate=gate,qualified=all(gate.values()))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("evidence",type=Path,help="Directory with six condition folders.")
    args = parser.parse_args()
    print(json.dumps(summarize(args.evidence),ensure_ascii=False,indent=2))
