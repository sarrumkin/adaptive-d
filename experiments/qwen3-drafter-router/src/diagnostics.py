"""Descriptive checks of the learning task and calibration. No test settings are chosen here."""
import csv
import json

import numpy as np

from analyze import divergence, same
from evidence import DATA, ROOT, read, rows_for, tps
from traces import HEADS


def details():
    train = np.load(DATA / "train/train.npz", allow_pickle=False)
    y = train["y"].astype(np.float64)
    holdout = np.load(DATA / "validation/oof.npz", allow_pickle=False)["prediction"]
    assert y.shape == holdout.shape
    prices = np.asarray(read(DATA / "cal/selection.json")["cost_s"])
    # These are estimates on the *same* training prefixes. A decision does not change the trace.
    # A true live decode can visit a different sequence of prefixes.
    indices = np.arange(len(y))
    choices = ((1 + holdout) / prices).argmax(1)
    oracle = ((1 + y) / prices).argmax(1)
    policies = {str(w): np.full(len(y), i) for i, w in enumerate(HEADS)}
    policies.update(internal=choices, clairvoyant=oracle)
    replay = {}
    for mode, decisions in policies.items():
        earned = y[indices, decisions]
        replay[mode] = dict(counts=np.bincount(decisions, minlength=3).tolist(),
                            accepted=float(earned.mean()), estimated_ms=float(prices[decisions].mean()*1000),
                            proxy_tps=float((1+earned).sum() / prices[decisions].sum()))

    def relation(h, mask):
        delta = y[mask, h] - y[mask, 2]
        return dict(n=len(delta), shorter=int((delta < 0).sum()), same=int((delta == 0).sum()),
                    longer=int((delta > 0).sum()), delta=float(delta.mean()))

    with (DATA / "panel.tsv").open() as f:
        labels = {(int(r["block"]), int(r["position"])): r["family"]
                  for r in csv.DictReader(f, delimiter="\t") if r["split"] == "train"}
    family = np.array([labels[b, i] for b, (i, _) in zip(train["block"], train["offsets"])])
    masks = {"all": np.ones(len(y), dtype=bool)}
    masks.update({name: family == name for name in sorted(set(family))})
    differences = {label: [relation(h, mask) for h in (0, 1)] for label, mask in masks.items()}
    cal = rows_for("cal")
    selection = read(DATA / "cal/selection.json")
    ar = {r["id"]: r for r in cal if r["mode"] == "ar"}
    disagreements = {}
    for r in cal:
        ref = ar[r["id"]]
        if same(r, ref):
            continue
        index = divergence(r, ref)
        record = dict(index=index, ar_length=len(ref["tokens"]), length=len(r["tokens"]),
                      ar_stop=ref["stop"], stop=r["stop"])
        if index is not None and index < min(len(ref["tokens"]), len(r["tokens"])):
            record.update(ar_id=ref["tokens"][index], id=r["tokens"][index])
        disagreements.setdefault(r["id"], {})[r["mode"]] = record
    sensitivity = {}
    for group, best in selection["selected"].items():
        keys = [mode for mode in selection["scores"] if mode.startswith(group + "-")]
        trials = []
        for b in range(6):
            pool = {mode: tps([r for r in cal if r["mode"] == mode and r["block"] != b]) for mode in keys}
            trials.append(max(pool, key=pool.get))
        ranked = sorted(keys, key=lambda mode: -selection["scores"][mode]["tps"])
        best_rate, second = [selection["scores"][mode]["tps"] for mode in ranked[:2]]
        sensitivity[group] = dict(leader=best, leave_block_out=trials, retained=trials.count(best),
                                  runner_up=ranked[1], margin_pct=100*(best_rate/second-1))
    # Descriptive decomposition within calibration only. All three use K=4.
    path = []
    for left, right in (("dspark-4", "fixed-151936"), ("fixed-151936", "fixed-32768")):
        a, b = [{r["id"]: r for r in cal if r["mode"] == m} for m in (left, right)]
        assert len(a) == 60 and set(a) == set(b)
        counters = ("draft_n", "draft_n_accepted", "draft_rounds")
        path.append(dict(before=left, after=right, pairs=len(a),
                         same_outputs=sum(same(a[i], b[i]) for i in a),
                         same_counts=sum(all(a[i]["timings"][k] == b[i]["timings"][k] for k in counters)
                                         for i in a),
                         change_pct=100*(tps(b.values())/tps(a.values())-1)))
    return dict(training_contrasts=differences, training_replay=replay, calibration_path=path,
                calibration_sensitivity=sensitivity, calibration_mismatches=disagreements)


def grid(path):
    selection = read(DATA / "cal/selection.json")
    with path.open("w") as stream:
        first = next(iter(selection["scores"].values()))
        out = csv.writer(stream, delimiter="\t", lineterminator="\n")
        out.writerow(["mode", "in_test", *first])
        for mode, row in selection["scores"].items():
            out.writerow([mode, int(mode in selection["test_modes"]), *[row[k] for k in first]])


if __name__ == "__main__":
    path = ROOT / "analysis/diagnostics.json"
    path.parent.mkdir(exist_ok=True)
    path.write_text(json.dumps(details(), indent=2, allow_nan=False) + "\n")
    grid(path.parent / "calibration.tsv")
