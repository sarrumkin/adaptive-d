"""Fast contracts for the five-way study. No server, model files or fitting."""
from pathlib import Path
import tempfile
import unittest

import numpy as np

from evaluation.design import modes, schedule, size
from evaluation.traces import HEADS, env_for, check_trace, EVENT
from training.labels import bounds
from training.train import targets


class RetentionTest(unittest.TestCase):
    def test_bounds_distinguish_rejection_from_end(self):
        proposal = [4, 5, 6, 7]
        self.assertEqual(bounds(proposal, [2]), (0, 0))
        self.assertEqual(bounds(proposal, [4, 2]), (1, 1))
        self.assertEqual(bounds(proposal, [4, 5]), (2, 4))
        self.assertEqual(bounds(proposal, []), (0, 4))
        self.assertEqual(bounds(proposal, proposal), (4, 4))

    def test_conditional_stock_miss_rescue(self):
        y = np.array([[[2, 2], [1, 1], [3, 3], [0, 4], [4, 4]]])
        truth, mask = [m.reshape(9, 4) for m in targets(y)]
        np.testing.assert_array_equal(truth[0], [1, 1, 0, 0])
        np.testing.assert_array_equal(mask[1], [1, 1, 0, 0])
        np.testing.assert_array_equal(mask[6], [0, 0, 1, 1])
        np.testing.assert_array_equal(truth[1, :2], [0, 1])
        np.testing.assert_array_equal(truth[6, 2:], [1, 0])
        self.assertEqual(mask[[3, 7]].sum(), 0)
        y[0, 0, 1] = 4
        with self.assertRaises(ValueError):
            targets(y)

    def test_balanced_reversed_blocks(self):
        selected = dict(ngram="ngram-2-4", dspark="dspark-4", dflash2="dflash2-3",
                        eagle3="eagle3-1", fixed="python", fixed8="python")
        for stage in ("test", "mixed"):
            methods = modes(stage, selected)
            self.assertEqual(len(methods), len(set(methods)))
            jobs = list(schedule(stage, methods))
            for b in range(12):
                block = [[m for s, p, i, m in jobs if i == b and p == rep] for rep in (0, 1)]
                self.assertCountEqual(block[0], methods)
                self.assertEqual(block[0], block[1][::-1])
            self.assertEqual(sum(size(s) for s, _, _, _ in jobs), len(methods)*24*size(stage))
        self.assertEqual(len(modes("test", selected)), 14)
        self.assertEqual(len(modes("calibrate")), 31)

    def test_trace_distinguishes_composition_at_fixed_width(self):
        ev = np.zeros(2, dtype=EVENT)
        ev["pos"] = [5, 6]
        ev["anchor"] = [4, 3]
        ev["chosen"] = [2, 3]
        ev["score"] = [[8, 7, 2, 1, 0], [8, 7, 0, 2, 1]]
        ev["ids"][:] = -1
        ev["ids"][0, 2] = 7
        ev["ids"][1, 3] = 9
        response = dict(tokens=[4, 3, 1], timings=dict(prompt_n=5, draft_rounds=2))
        vocab = [[], [], [7], [9], [10]]
        check_trace(ev, "specialists", [response], vocab)
        with self.assertRaises(AssertionError):
            check_trace(ev, "once", [response], vocab)
        ev["ids"][1, 3, 1] = 7
        with self.assertRaises(AssertionError):
            check_trace(ev, "specialists", [response], vocab)

    def test_modes_reuse_one_policy(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            weights = root / "router.bin"
            weights.touch()
            for name in HEADS:
                self.assertNotIn("QROUTER_WEIGHTS", env_for(root, name))
            for name in ("once", "round", "general", "specialists"):
                env = env_for(root, name, weights=weights)
                self.assertEqual(env["QROUTER_WEIGHTS"], str(weights))
                self.assertEqual(env["QROUTER_MODE"], name)


class CalibrationTest(unittest.TestCase):
    def test_equal_cost_routes_by_composition(self):
        from training.qwen import expected, optimum
        logits = np.zeros((2, 9, 4))
        logits[0, 3], logits[0, 7] = -30, 30
        logits[1, 4], logits[1, 8] = -30, 30
        mu = expected(logits.reshape(2, 36))
        self.assertAlmostEqual(mu[0, 0], 3)
        self.assertAlmostEqual(mu[0, 3], 5)
        rate, action = optimum(mu, [25, 20, 19, 19, 19])
        self.assertAlmostEqual(rate, 5 / 19)
        self.assertEqual(action.tolist(), [3, 4])

    def test_pooled_optimum_agrees_with_exhaustive_search(self):
        from itertools import product
        from training.qwen import optimum
        mu = np.random.default_rng(42).uniform(1, 5, size=(4, 5))
        costs = np.asarray([10, 7, 5, 5, 5])
        rate, action = optimum(mu, costs)
        best = max(sum(mu[i, h] for i, h in enumerate(a)) / sum(costs[h] for h in a)
                   for a in product(range(5), repeat=4))
        self.assertAlmostEqual(rate, best)
        self.assertEqual(action.tolist(), (mu - rate * costs).argmax(1).tolist())

    def test_model_round_trip(self):
        from training.qwen import export, load, PARAMS, SHAPES
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "policy.bin"
            model = {k: np.full(shape, i + 1, "<f4") for i, (k, shape) in
                     enumerate(zip(PARAMS, SHAPES))}
            prices = [25, 20, 19, 19, 19]
            export(path, model, prices, .1)
            loaded, cost, rate = load(path)
            self.assertEqual(rate, .1)
            self.assertEqual(cost.tolist(), prices)
            for name, original in model.items():
                np.testing.assert_array_equal(original, loaded[name])
            with path.open("ab") as stream:
                stream.write(b"extra")
            with self.assertRaises(ValueError):
                load(path)
