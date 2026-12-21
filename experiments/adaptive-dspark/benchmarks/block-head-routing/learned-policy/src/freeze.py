"""Lock measured prices, learned control and challenger before collecting held-out labels."""
import json
import numpy as np

from common import emit, read, sha, write
from controls import HEADS
from policy import choose, expected, price_vector, score
from samples import Sample


def check_scores(path, key, model):
    with np.load(path/(key+".npz"), allow_pickle=False) as record:
        mu = expected(record["logits"], model["objective"])
        a = choose(mu, model["policy"])
        assert np.array_equal(a, record["choice"])
    return mu, a


def freeze(labels, calibration, models, name_to_dir):
    cost = price_vector(calibration["cost"]["all"])
    fixed = HEADS.index(calibration["winners"]["public"])
    cal = Sample(labels, "cal")
    direct = Sample(labels, "direct_cal")
    rooms = {"cal": cal, "direct_cal": direct}
    controls = {}
    for key, group in rooms.items():
        controls[key] = {}
        for panel in np.unique(group.panel):
            subset = group.y[group.panel == panel]
            fixed_rates = ((1+subset[..., 0]).mean(0)/cost)
            controls[key][str(panel)] = dict(rates=fixed_rates.tolist(),
                                             best=HEADS[int(fixed_rates.argmax())])
    candidates = {}
    for name, run_id in models.items():
        path = name_to_dir(name)
        model = read(path/"model.json")
        assert sha(path/"weights.npz") == model["weights_sha256"]
        result = dict(run=run_id, model=model)
        for key, sample in rooms.items():
            mu, a = check_scores(path, key, model)
            indices = sample.panel == "public"
            stats = score(sample.y[indices], cost, a[indices], fixed)
            ref = read(path/"summary.json")[key]["public"]
            assert all(ref[k] == v for k, v in stats.items())
            result[key] = stats
        candidates[name] = result
    assert "pilot" in candidates and candidates["pilot"]["model"]["architecture"] == "pilot"
    selected = max((key for key in candidates if key != "pilot"),
                   key=lambda key: candidates[key]["cal"]["ratio"])
    return dict(candidates=candidates, winner=selected, fixed=HEADS[fixed],
                lexicon_sha256=sha(labels/"lexicon.npz"),
                prices=cost.tolist(), proxy_fixed=controls, heads=HEADS,
                selection="Highest lower-bound progress per ms on open public calibration. Pilot is a reference.",
                required_ratio=1.03)


def run(root, out, cfg):
    labels = out.parent/cfg["labels"]
    calibration = read(out.parent/cfg["calibration"]/"summary.json")
    models = cfg["models"]
    result = freeze(labels, calibration, models, lambda k: out.parent/models[k])
    write(out/"decision.json", result)
    ratios = {n: v["cal"]["ratio"] for n, v in result["candidates"].items()}
    emit("select", len(ratios), len(ratios), "models", ratio=ratios[result["winner"]])
    print("FINAL selection", json.dumps(dict(selected=result["winner"], ratios=ratios,
          fixed=result["fixed"], skip_test_until_sha256=sha(out/"decision.json"))))
