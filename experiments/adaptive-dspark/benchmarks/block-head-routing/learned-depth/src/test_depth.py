"""Synthetic tests for the secondary K4 length analysis."""
from itertools import product
from pathlib import Path
import sys
import unittest
from unittest.mock import patch
from types import SimpleNamespace

import numpy as np

if (Path(__file__).resolve().parents[2]/"learned-policy/src").exists():
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]/"learned-policy/src"))
from depth_fit import apply, features, monotone, ridge
from depth_inputs import EARLY, head_means, outcome_probabilities, targets
from depth_test import compatible, panelscore, rmse
from policy import expected


class DepthTests(unittest.TestCase):
    def test_native_matches_actual_router(self):
        z = np.random.default_rng(42).normal(size=(250, 36))*10
        idx = np.arange(len(z))
        h = idx % 5
        raw = outcome_probabilities(z, h)
        np.testing.assert_allclose(1+monotone(raw).sum(1), expected(z, "retention")[idx, h])

    def test_probe_inputs_precede_the_choice(self):
        rng = np.random.default_rng(42)
        split = SimpleNamespace(study=None, key="unused", head=np.arange(5),
            part=SimpleNamespace(data=dict(confidence=rng.normal(size=(5, 3)))),
            z=rng.normal(size=(5, 36)), native=rng.random((5, 4)))
        prefix = rng.normal(size=(5, 64))
        frozen = {name: rng.normal(size=(5, 36)) for name in ("early", "lexical")}
        with patch("depth_fit.read_inputs", lambda study, name, key: frozen[name]):
            a = features(split, prefix)
            split.z *= 4
            split.head = split.head[::-1]
            split.native += 1
            split.part.data["confidence"] /= 10
            b = features(split, prefix)
        for k in EARLY:
            np.testing.assert_array_equal(a[k], b[k])
        for k in ("calibrated", "confidence"):
            self.assertFalse(np.array_equal(a[k], b[k]))

    def test_monotonicity_and_conservation(self):
        q = np.array([[0, .7, .8, .5], [1., .3, .7, .2], [1.4, .4, .3, -1.]])
        p = monotone(q)
        np.testing.assert_allclose(p, [[.5]*4, [1., .5, .5, .2], [1., .4, .3, 0.]])
        np.testing.assert_allclose(monotone(p), p)

    def test_means_and_fallback(self):
        a = np.array([4, 0, 3, 2, 1])
        q = targets(a)
        h = np.array([0, 0, 2, 2, 2])
        ref = head_means(q, h)
        self.assertEqual(ref["counts"], [2, 0, 3, 0, 0])
        self.assertEqual(ref["by_head"][1], q.mean(0).tolist())
        np.testing.assert_allclose(np.array(ref["by_head"]).sum(1), [2.]*5)
        x = np.ones((5, 2))
        np.testing.assert_allclose(apply(x, ridge(x, q)), np.tile(q.mean(0), (5, 1)))

    def test_interval_matches_enumeration(self):
        bounds = np.array([[1, 1], [1, 4], [2, 4], [0, 4], [3, 3]])
        rng = np.random.default_rng(42)
        for _ in range(25):
            p, b = 4*rng.random((2, len(bounds)))
            vals = []
            for labels in product(*(range(a, m+1) for a, m in bounds)):
                y = np.array(labels)
                vals.append(1-rmse(y, p)/rmse(y, b))
            np.testing.assert_allclose(compatible(bounds, p, b), [min(vals), max(vals)])

    def test_uneven_blocks_are_pooled(self):
        block = np.repeat(np.arange(12), np.arange(1, 13))
        a = block % 5
        q = targets(a)
        ref = np.ones_like(q)*.5
        result = panelscore(np.column_stack((a, a)), block % 3, block,
                             block % 2, dict(native=q, head=ref, global_mean=ref), {})
        self.assertAlmostEqual(result["scores"]["head"]["rmse"], rmse(a, 2))
        np.testing.assert_allclose(result["scores"]["native"]["compare"]["head"]["ci"], [1., 1.])
        self.assertTrue(result["meets_threshold"])


if __name__ == "__main__":
    unittest.main()
