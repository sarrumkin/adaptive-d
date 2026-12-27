"""Synthetic checks of paired inference. No real test responses are read."""
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
from analyze import effects, one_summary, tables
from audit import accepted_per_round, tag
from traces import EVENT


def example():
    modes = ["ar", "dspark-4", "dflash2-3", "eagle3-4", "fixed-32768", "adaptive"]
    rows, events, processes = [], {}, {}
    for mode in modes:
        for rep in range(2):
            for block in range(12):
                for i in range(10):
                    tokens = [9, 6, 8, 2, 3, 5]
                    if mode == "eagle3-4" and block == rep == i == 0:
                        tokens[3] = 4
                    timing = dict(predicted_ms=50 if mode == "adaptive" else 60, prompt_n=7, draft_rounds=2,
                                  draft_n=7, draft_n_accepted=3, prompt_ms=20)
                    row = dict(id=f"{block}/{i}", rep=rep, block=block, position=i,
                               family=["math", "code", "qa", "translation"][i%4], mode=mode,
                               tokens=tokens, timings=timing, wall_s=.1, stop="eos")
                    rows.append(row)
                    name = tag(row)
                    processes[name] = dict(startup_s=1., warm=dict(wall_s=.04))
                    if mode == "adaptive":
                        trace = events.setdefault(name, np.zeros(20, dtype=EVENT))
                        trace["request"][2*i:2*i+2] = i+1
                        trace["pos"][2*i:2*i+2] = [7, 10]
                        trace["chosen"][2*i:2*i+2] = [2, 0]
                        trace["ids"][2*i, 2, :2] = [6, 8]
                        trace["ids"][2*i+1, 0, 0] = 3
                        trace["decision_us"][2*i:2*i+2] = [35., 65.]
    return rows, modes, events, processes


class Analysis(unittest.TestCase):
    def test_exactness_and_transitions(self):
        report = one_summary(*example())
        self.assertEqual(report["methods"]["eagle3-4"]["any_mismatch"], 1)
        self.assertEqual(report["methods"]["eagle3-4"]["repeat_mismatches"], 1)
        self.assertEqual(report["mismatches"][0]["first_different_index"], 3)
        self.assertEqual(report["subsets"]["exact_all"]["n"], 239)
        self.assertEqual(report["heads"]["all"]["switches"], 240)
        self.assertEqual(report["heads"]["all"]["switched_requests"], 240)
        self.assertEqual(report["heads"]["all"]["counts"], [240, 0, 240])
        self.assertEqual(report["heads"]["all"]["accepted_histogram"][0], [0, 240, 0, 0, 0])
        self.assertEqual(report["fixed_comparison"]["ar"]["effect_pct"], 0.)
        for pair in report["comparison"].values():
            np.testing.assert_allclose(pair["ci95_pct"], [20., 20.])
            np.testing.assert_allclose(pair["ci99_pct"], [20., 20.])
            self.assertEqual(pair["wins"], 12)
        self.assertTrue(report["primary"]["exact"])
        self.assertFalse(report["leadership"]["all_exact"])
        with tempfile.TemporaryDirectory() as dest:
            tables(Path(dest), report)
            self.assertEqual(report, json.loads((Path(dest)/"summary.json").read_bytes()))

    def test_terminal_accepted_eos_and_extra_target_step(self):
        ev = np.zeros(1, dtype=EVENT)
        ev["pos"] = 8
        ev["ids"][0, 0, :2] = [4, 151645]
        r = dict(id="terminal", tokens=[50, 4, 151645], timings=dict(prompt_n=8, draft_n_accepted=2))
        self.assertEqual(accepted_per_round(ev, r).tolist(), [2])
        r.update(tokens=[50, 4, 9, 1])
        r["timings"]["draft_n_accepted"] = 1
        self.assertEqual(accepted_per_round(ev, r).tolist(), [1])
        r["timings"]["draft_n_accepted"] = 2
        with self.assertRaises(AssertionError):
            accepted_per_round(ev, r)

    def test_blocks_resampled_together(self):
        # If both passes have the same weight, swapping their times within each block changes nothing.
        a = [dict(block=i, tokens=[1, 2], timings={"predicted_ms": t}) for i in range(12)
             for t in (10, 300)]
        b = [dict(block=i, tokens=[1, 2], timings={"predicted_ms": t}) for i in range(12)
             for t in (300, 10)]
        d = np.eye(12, dtype=int) * 12
        diff = effects({"adaptive": a, "fixed": b}, d)["fixed"]
        self.assertEqual(diff["ci99_pct"], [0., 0.])
        self.assertEqual(diff["effect_pct"], 0.)
