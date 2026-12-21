"""Shared readers for the fixed vocabulary policy; no retraining and no head substitution."""
import hashlib
from pathlib import Path

import numpy as np

from common import STUDY, read, sha
from controls import HEADS
from policy import choose, expected
from samples import Sample

K = 4
CAL = ("cal", "direct_cal")
TEST = ("test", "direct_test")
MARKS = np.arange(1, K+1)
EXPECTED = dict(cal=dict(public=2388, chat=583, mixed=1451), direct_cal=dict(public=2997, mixed=1258),
                test=dict(public=4919, chat=1758, mixed=3011), direct_test=dict(public=5829, mixed=2871))
EARLY = ("prefix", "lexical", "early")
PROBES = (*EARLY, "confidence", "calibrated")


def clauses(study, cfg):
    for subpath, digest in cfg["inputs"].items():
        if sha(study/subpath) != digest:
            raise ValueError(f"Depth input changed: {subpath}")
    record = read(study/"decision.json")
    assert record["winner"] == "augmented" and record["heads"] == list(HEADS)
    spec = record["candidates"]["augmented"]["model"]
    assert spec["objective"] == "retention" and spec["features"] == "shared"
    return record


def outcome_probabilities(z, h):
    """Native signal of the already selected head before vocabulary projection."""
    p = 1/(1+np.exp(-np.clip(z.astype("d"), -80, 80)))
    rows = len(h)
    p = p.reshape(rows, 2*len(HEADS)-1, K)
    s = p[:, 0]
    a = s.copy()
    i = np.flatnonzero(h)
    miss = p[i, h[i]]
    rescue = p[i, len(HEADS)-1+h[i]]
    a[i] = s[i]*(1-miss)+(1-s[i])*rescue
    return a


def digest(a):
    return hashlib.sha256(np.asarray(a, dtype="<i4").tobytes()).hexdigest()


def read_inputs(study, name, key):
    """Read the recorded network outputs. No vocabulary names from the early networks."""
    origin = "models" if key in CAL else "predictions"
    with np.load(study/"data"/origin/name/(key+".npz"), allow_pickle=False) as data:
        if name != "augmented":
            return data["logits"]
        return data["logits"], data["choice"]


class Selected:
    def __init__(self, study, key):
        assert key in CAL+TEST
        self.key = key
        self.study = study
        self.part = Sample(study/"data/labels", key)
        model = read(study/"decision.json")["candidates"]["augmented"]["model"]
        self.z, self.head = read_inputs(study, "augmented", key)
        mu = expected(self.z, model["objective"])
        np.testing.assert_array_equal(choose(mu, model["policy"]), self.head)
        self.native = outcome_probabilities(self.z, self.head)
        pos = np.arange(len(self.head))
        np.testing.assert_allclose(1+self.native.sum(1), mu[pos, self.head], atol=1e-12, rtol=0)
        self.bounds = self.part.y[pos, self.head].astype("i4")
        assert self.bounds.shape == (len(self.z), 2)
        assert np.isfinite(self.z).all() and (self.bounds[:, 0] <= self.bounds[:, 1]).all()
        self.panels = {k: self.part.panel == k for k in EXPECTED[key]}
        assert {k: int(take.sum()) for k, take in self.panels.items()} == EXPECTED[key]
        assert sum(EXPECTED[key].values()) == len(self.z)
        self.fingerprint = digest(self.head)


def targets(a):
    return (a[:, None] >= MARKS).astype("d")


def head_means(truth, h):
    """Empirical E[1(A>=j) | H] with a global fallback for unseen heads."""
    count = np.bincount(h, minlength=len(HEADS))
    overall = truth.mean(0)
    by_head = np.tile(overall, (len(count), 1))
    for j in np.flatnonzero(count):
        by_head[j] = truth[h == j].mean(0)
    return dict(n=len(h), counts=count.tolist(), global_mean=overall.tolist(),
                by_head=by_head.tolist())
