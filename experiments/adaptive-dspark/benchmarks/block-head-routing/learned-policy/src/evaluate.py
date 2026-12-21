"""Score immutable models on the predeclared test queues. Keep per-anchor predictions."""
import json
import sys

import numpy as np

from common import STUDY, emit, read, sha, write
from controls import HEADS
from events import run as label
from freeze import check_scores
from metrics import (RESAMPLES, SEED, report, timing_scenarios, crossing,
                     examples, path_calibration, action_sets)
from native import guard
from policy import choose, expected
from samples import Sample, forward

TESTS = ("test", "direct_test")


def summarize(labels, predictions, decision, controls, pilot, calibration_labels=None):
    selected = decision["winner"]
    scenarios = timing_scenarios(controls, pilot)
    assert np.array_equal(scenarios["all"], decision["prices"])
    result = dict(seed=SEED, bootstraps=RESAMPLES, selected=selected, heads=HEADS,
                  public_fixed=decision["fixed"], calibration=controls["metrics"]["public"],
                  prices={k: v.tolist() for k, v in scenarios.items()})
    cal = Sample(calibration_labels or labels, "cal")
    policy = decision["candidates"][selected]["model"]["policy"]
    assert decision["fixed"] == "stock" and policy["prices"] == decision["prices"]
    result["path_calibration"] = {
        str(panel): path_calibration(cal.y[cal.panel == panel], scenarios["all"],
                                     controls["metrics"][panel])
        for panel in np.unique(cal.panel)}
    for key in TESTS:
        sample = Sample(labels, key)
        mu, actions = {}, {}
        for name, spec in decision["candidates"].items():
            mu[name], actions[name] = check_scores(predictions/name, key, spec["model"])
            assert len(mu[name]) == len(sample.y)
        details = {}
        for panel in np.unique(sample.panel):
            other = decision["proxy_fixed"][key.replace("test", "cal")][panel]["best"]
            details[str(panel)] = report(sample, panel, actions, mu, selected,
                                         controls, scenarios, HEADS.index(other))
            info = details[str(panel)]
            info["restricted"], info["path"] = action_sets(
                sample, panel, mu[selected], actions[selected], policy,
                result["path_calibration"][panel])
            fixed = HEADS.index(info["fixed"])
            info["examples"] = examples(sample, panel, actions[selected], mu[selected], scenarios["all"], fixed)
            if panel == "mixed":
                info["crossing"] = crossing(sample, actions[selected], scenarios["all"], fixed)
        result[key] = details
    return result


def infer(labels, predictions, root, decision, lookup, tick, notify):
    for i, (name, spec) in enumerate(decision["candidates"].items()):
        path = lookup(name, spec["run"])
        model = spec["model"]
        assert sha(path/"weights.npz") == model["weights_sha256"]
        with np.load(path/"weights.npz", allow_pickle=False) as arrays:
            weights = dict(arrays)
        dest = predictions/name
        dest.mkdir(parents=True, exist_ok=True)
        for key in TESTS:
            sample = Sample(labels, key)
            logits = forward([sample], root, model, weights, tick)
            mu = expected(logits, model["objective"])
            a = choose(mu, model["policy"])
            np.savez_compressed(dest/(key+".npz"), logits=logits, choice=a)
            print("FROZEN PREDICTION", key, name, model["weights_sha256"], len(a),
                  np.bincount(a, minlength=len(HEADS)).tolist())
        notify(i+1)


def run(root, out, cfg):
    sys.path.insert(0, str((root/STUDY).parents[2]/"dynaspec/training"))
    from fit import DutyCycle
    lock = out.parent/cfg["selection"]/"decision.json"
    assert sha(lock) == cfg["decision"]
    decision = read(lock)
    assert tuple(cfg["keys"]) == TESTS
    for source in set(cfg["traces"].values()):
        assert read(out.parent/source/"metadata.json")["stage"]["decision"] == cfg["decision"]
    labels = out/"labels"
    labels.mkdir()
    label(root, labels, cfg)
    old_labels = out.parent/cfg["training_labels"]
    assert read(labels/"schema.json") == read(old_labels/"schema.json")
    assert sha(old_labels/"lexicon.npz") == decision["lexicon_sha256"]
    pace = DutyCycle()
    pace.target = cfg["active_fraction"]
    guard(out)
    def notify(i):
        emit("verify", i, len(decision["candidates"]), "models")
    infer(labels, out/"predictions", root, decision, lambda name, run_id: out.parent/run_id,
          pace.tick, notify)
    controls = read(out.parent/cfg["calibration"]/"summary.json")
    pilot = read((root/STUDY).parent/"lfm-pilot/summary.json")
    summary = summarize(labels, out/"predictions", decision, controls, pilot, old_labels)
    write(out/"summary.json", summary)
    selected = decision["winner"]
    for key in TESTS:
        for panel, s in summary[key].items():
            print("PANEL", key, panel, "prompts", s["prompts"], "eligible", s["eligible"],
                  "ratio", {name: v["ratio"] for name, v in s["models"].items()},
                  "oracle", s["oracle"]["ratio"], "selected", json.dumps(s["models"][selected]))
    main = summary["test"]["public"]
    emit("score", 1, 1, "reports", ratio=main["models"][selected]["ratio"],
         oracle=main["oracle"]["ratio"])
    print("FINAL holdout", json.dumps(dict(selected=selected, fixed=main["fixed"],
          public=main["models"][selected], vs_pilot=main["vs_model"]["pilot"],
          sha256=sha(out/"summary.json"))))
    pace.tick(force=True)
