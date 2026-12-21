"""Verify the frozen depth study from Git. Add --full to check every raw LFM state."""
import argparse
import json
from pathlib import Path
import sys
import tarfile

import numpy as np

HERE = Path(__file__).resolve().parents[1]
PARENT = HERE.parent/"learned-policy"
ROOT = PARENT.parents[4]
DATA = HERE/"data"
sys.path.insert(0, str(PARENT/"src"))
from common import read, sha
from depth_base import baseline
from depth_fit import fit, prior_projection, prior_weights
from depth_inputs import CAL, TEST, Selected, clauses
from depth_test import evaluate
from policy import model_features
from reproduce import same


def check_run(record, prefix, output):
    file = HERE/record["snapshot"]
    log = HERE/record["log"]
    assert record["status"] == "done" and record["answered"]
    assert sha(file) == record["snapshot_sha256"] and sha(log) == record["log_sha256"]
    with tarfile.open(file) as snapshot:
        assert json.load(snapshot.extractfile("stage.json")) == record["config"]
        assert snapshot.extractfile("depth-protocol.md").read() == (HERE/"protocol.md").read_bytes()
        for path in (HERE/"src").glob("depth_*.py"):
            if path.name in snapshot.getnames():
                assert path.read_bytes() == snapshot.extractfile(path.name).read()
    lines = log.read_text().splitlines()
    meta = json.loads(lines[0].removeprefix("LFM vocabulary K4 "))
    assert meta["run"] == record["run_id"] and meta["commit"] == record["commit"]
    assert meta["stage"] == record["config"]
    final, = [v for v in lines if v.startswith(prefix)]
    assert json.loads(final.removeprefix(prefix))["sha256"] == sha(output)
    clauses(PARENT, record["config"])


def check_projection(key, digests, expected_choices, full):
    split = Selected(PARENT, key)
    assert split.fingerprint == expected_choices
    path = DATA/(key+".npz")
    assert digests[key] == sha(path)
    with np.load(path, allow_pickle=False) as f:
        values = f["prefix"]
    if full:
        take = np.arange(len(values))
        actual = prior_projection(ROOT, split, lambda: None)
    else:
        w = prior_weights(PARENT)
        with np.load(PARENT/"data/labels"/(key+"-hidden.npz")) as f:
            take, h = f["indices"], f["hidden"][:, 0]
        x = np.column_stack((split.part.data["lex"][take], h))
        actual = model_features(x, w, "mlp") @ w["a"]+w["b"]
    np.testing.assert_allclose(actual, values[take], atol=2e-5, rtol=2e-5)
    print(key, "verified", len(split.head), "choices and", len(take), "early projections")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--full", action="store_true")
    args = parser.parse_args()
    first, second, last = read(HERE/"runs.json")
    assert first["finished_msk"] <= second["created_msk"] < last["created_msk"]
    assert second["finished_msk"] < last["created_msk"]
    assert second["config"]["reference"] == last["config"]["reference"] == first["run_id"]
    assert last["config"]["fitting"] == second["run_id"]
    assert last["config"]["coef_sha256"] == sha(DATA/"coefficients.json")
    assert second["config"]["ref_sha256"] == last["config"]["ref_sha256"] == sha(DATA/"base.json")
    for record in (first, second):
        assert not any("test" in k for k in record["config"]["inputs"])
    check_run(first, "FINAL depth baseline ", DATA/"base.json")
    check_run(second, "FINAL depth fit ", DATA/"coefficients.json")
    check_run(last, "FINAL depth test ", HERE/"summary.json")
    ref = baseline(PARENT)
    same(ref, read(DATA/"base.json"))
    frozen = read(DATA/"coefficients.json")
    result = read(HERE/"summary.json")
    for key in CAL:
        check_projection(key, frozen["projections"], ref[key]["choice_sha256"], args.full)
    for key in TEST:
        check_projection(key, result["projections"], result["choice_sha256"][key], args.full)
    rebuilt = fit(PARENT, DATA, ref)
    same(rebuilt, {k: v for k, v in frozen.items() if k != "projections"})
    measured = evaluate(PARENT, DATA, ref, frozen, result["projections"])
    same(measured, result)
    print("Matched means, fitted probes and every length metric.")
    for key in TEST:
        for panel, detail in result[key].items():
            score = detail["scores"]
            print(key, panel, "head", score["head"]["rmse"], "native", score["native"]["rmse"],
                  "relative RMSE reduction", score["native"]["compare"]["head"]["reduction"])


if __name__ == "__main__":
    main()
