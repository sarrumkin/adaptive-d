"""Offline contracts for the DFlash2 router and matched experiments."""
from pathlib import Path
import tempfile
import unittest

import numpy as np

from evaluation.dflash2.design import (DSPARK, MAGIC, OLD, PANELS, STOCK, methods, requests,
                                        runtime, schedule, select)
from evaluation.dflash2.fit import oracle
from evaluation.dflash2.verify import T, walk
from evaluation.humaneval import panel as human
from evaluation.traces import HEADS
from training.qwen import export, load


class DFlash2Test(unittest.TestCase):
    def setUp(self):
        self.selected = dict(fixed="fr32", compact="fr32", fixed8="python")

    def test_unique_balanced_pairs(self):
        planned = {"verify": 45, "pilot": 40, "calibrate": 420, "teacher": 300,
                   "train": 485, "test": 3600, "mixed": 192, "humaneval": 3280}
        for stage, count in planned.items():
            modes = methods(stage, self.selected)
            self.assertEqual(len(modes), len(set(modes)))
            self.assertEqual(requests(stage, self.selected), count)
            if stage in PANELS:
                jobs = list(schedule(stage, self.selected))
                for b in range(16 if stage == "humaneval" else 12):
                    orders = [[m for s, p, j, m in jobs if j == b and p == rep] for rep in (0, 1)]
                    self.assertCountEqual(orders[0], modes)
                    self.assertEqual(orders[0], orders[1][::-1])
        self.assertIn(OLD, methods("test", self.selected))
        self.assertIn(STOCK, methods("test", self.selected))
        for fixed in HEADS:
            cfg = dict(fixed=fixed, fixed8="python")
            self.assertIn(fixed, methods("humaneval", cfg))
            self.assertEqual(requests("humaneval", cfg), 3280 if fixed in ("python", "fr32") else 3608)
        self.assertEqual(requests("mixed", dict(fixed="python", fixed8="python")), 168)

    def test_humaneval_overlap(self):
        history = human.index()
        self.assertEqual([sum(human.in_panel(r["history"], p) for r in history)
                          for p in ("all", "heldout", "unseen")], [164, 134, 68])

    def test_route_and_instrumentation(self):
        with tempfile.TemporaryDirectory() as tmp:
            work = Path(tmp)
            model = dict(weights=work/"new", transfer=work/"transfer", fixed="python")
            model["weights"].touch()
            model["transfer"].touch()

            def run(mode, split="test", stage="test"):
                return runtime(work, work, "batch", model, stage, split, mode)

            self.assertEqual(run(STOCK), (STOCK, STOCK, {}, None))
            self.assertEqual(run(OLD)[0], "dspark-4")
            self.assertEqual(run(OLD)[2]["QROUTER_WEIGHTS"], str(DSPARK))
            for mode in (*HEADS, "once", "round", "general", "specialists"):
                backend, actual, env, events = run(mode)
                self.assertEqual((backend, actual), (STOCK, mode))
                self.assertEqual(env["QROUTER_EVENTS"], str(events))
                self.assertFalse({"QROUTER_LATTICE", "QROUTER_LOGITS", "QROUTER_PROFILE",
                                  "QROUTER_STATES"} & env.keys())
            self.assertEqual(run("round")[2]["QROUTER_WEIGHTS"], str(model["weights"]))
            self.assertEqual(run("transfer", "cal", "train")[2]["QROUTER_WEIGHTS"], str(model["transfer"]))
            self.assertEqual(run("shadow", "cal", "train")[1], model["fixed"])
            self.assertIn("QROUTER_SHADOW", run("shadow", "cal", "train")[2])
            self.assertIn("QROUTER_AUDIT", run(STOCK, "dev", "verify")[2])
            self.assertIn("QROUTER_LOGITS", run("teacher", "dev", "verify")[2])
            self.assertNotIn("QROUTER_LOGITS", run("teacher", "cal", "teacher")[2])

    def test_header_prevents_cross_load(self):
        with self.assertRaises(ValueError):
            load(DSPARK, magic=MAGIC)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "router.bin"
            w, cost, rate = load(DSPARK)
            export(path, w, cost, rate, magic=MAGIC)
            with self.assertRaises(ValueError):
                load(path)
            check, other, lam = load(path, magic=MAGIC)
            for k in w:
                np.testing.assert_array_equal(w[k], check[k])
            np.testing.assert_array_equal(cost, other)
            self.assertEqual(rate, lam)

    def test_selector_uses_actual_predecessor_indices(self):
        ids = np.arange(4*T).reshape(4, T) + 6000
        scores = np.zeros((4, T, T))
        scores[0, 0, 4], scores[1, 4, 9], scores[2, 9, 2], scores[3, 2, 8] = 9, 8, 7, 6
        scores[1:, 0, 15] = 20
        self.assertEqual(walk(ids, scores), [6004, 6025, 6034, 6056])

    def test_oracle_and_truncation(self):
        y = np.zeros((2, 5, 2), dtype="i1")
        y[0, 0] = 4
        y[1, 1] = [3, 4]
        bounds = oracle(y, np.ones(5))
        self.assertAlmostEqual(bounds["lower"]["proxy_tps"], 4500)
        self.assertAlmostEqual(bounds["upper"]["proxy_tps"], 5000)
        self.assertAlmostEqual(bounds["lower"]["delta_pct"], 50)
        self.assertEqual(bounds["lower"]["selections"], [1, 1, 0, 0, 0])

    def test_calibration_price_is_weighted_by_round(self):
        rows = []
        for m in methods("calibrate"):
            n = 0 if m == "ar" else 2 if m == "russian" else 1
            ms = 1 if m in ("fr32", "python") else 2
            for i in range(60):
                rows.append(dict(mode=m, id=str(i), tokens=[1, 2], stop="eos",
                                 timings=dict(draft_rounds=n, predicted_ms=ms)))
        selected = select(rows)
        self.assertEqual(selected["selected"], self.selected)
        self.assertEqual(selected["prices_ms"], [2, 1, 1.25, 1.25, 1.25])
