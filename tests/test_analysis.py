"""Small deterministic panels exercise the same estimators as the held-out runs."""
from copy import deepcopy
import unittest

import numpy as np

from evaluation.comparisons import analyze_panel, check_design, paired, resample
from evaluation.design import modes, schedule
from evaluation.engine import tps


SELECTED = dict(ngram="ngram-2-4", dspark="dspark-4", dflash2="dflash2-3",
                eagle3="eagle3-1", fixed="fr32", fixed8="russian")


def panel():
    rows = []
    for split, rep, block, mode in schedule("mixed", modes("mixed", SELECTED)):
        ids = [42, 43, 44, 151645]
        seconds = (block + 1) * (1 if mode == "round" else 2)
        rows.append(dict(mode=mode, block=block, position=0, rep=rep, split=split,
                         family="mixed", id=f"sample{block}", tokens=ids, stop="eos",
                         slot=0, timings=dict(predicted_ms=seconds*1000, predicted_n=len(ids),
                                              cache_n=0, prompt_n=10), wall_s=seconds+.5))
    return rows


class AnalysisTest(unittest.TestCase):
    def test_pooled_tps_counts_subsequent_eos_and_excludes_first_token(self):
        rows = [r for r in panel() if r["mode"] == "round"]
        self.assertAlmostEqual(tps(rows), 36 / sum(range(1, 13)))
        self.assertNotAlmostEqual(tps(rows), np.mean([tps([r]) for r in rows]))

    def test_differences_and_stop_reasons_do_not_filter_speed(self):
        rows = panel()
        candidates = [r for r in rows if r["mode"] == "round"]
        candidates[2]["tokens"][1] = 45
        candidates[3]["stop"] = "limit"
        candidates[4]["stop"], candidates[4]["tokens"][1] = "limit", 0
        data = analyze_panel(rows, "mixed", SELECTED)
        stat = data["methods"]["round"]
        self.assertEqual((stat["mismatched_ids"], stat["mismatched_stops"],
                          stat["mismatched_pairs"]), (2, 2, 3))
        self.assertEqual(stat["responses"], 24)
        self.assertEqual(stat["counted_tokens"], 72)
        effect = data["contrasts"][0]
        self.assertEqual((effect["wins"], effect["blocks"]), (12, 12))
        self.assertAlmostEqual(effect["delta_pct"], 100)
        np.testing.assert_allclose(effect["ci95_pct"], [100, 100])

    def test_unpaired_inputs_and_missing_runs_raise(self):
        rows = panel()
        for bad in (rows[:-1], list(reversed(rows))):
            with self.assertRaises(ValueError):
                check_design(bad, "mixed", SELECTED)
        bad = deepcopy(rows)
        bad[-1]["id"] = "unpaired"
        with self.assertRaises(ValueError):
            check_design(bad, "mixed", SELECTED)
        with self.assertRaises(ValueError):
            paired(rows[:1], bad[-1:], resample(1))

    def test_draws_preserve_the_number_of_blocks(self):
        weights = resample(12)
        self.assertEqual(weights.shape, (50_000, 12))
        self.assertTrue((weights.sum(axis=1) == 12).all())
        np.testing.assert_array_equal(weights, resample(12))
