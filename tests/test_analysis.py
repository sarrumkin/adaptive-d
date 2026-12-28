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

    def test_ngram_has_no_progress_per_round_on_fallback_steps(self):
        from evaluation.comparisons import summarize_method
        ar = [row for row in panel() if row["mode"] == "ar"]
        rows = deepcopy(ar)
        for row in rows:
            row["mode"] = "ngram-2-4"
        rows[0]["timings"].update(draft_rounds=1, draft_n=4, draft_n_accepted=1)
        result = summarize_method(rows, ar)
        self.assertIsNone(result["tokens_per_round"])
        self.assertEqual(result["rounds"], 1)
        self.assertEqual(result["acceptance"], .25)
        self.assertEqual(result["tps"], tps(ar))

    def test_same_prefix_must_yield_the_same_scores_and_first_choice(self):
        from evaluation.analyze import compare_first_actions
        from evaluation.traces import EVENT, ROUTED
        group = {mode: np.zeros(1, dtype=EVENT)[0] for mode in ROUTED}
        before = {(0, "example"): group}
        group["specialists"]["chosen"] = 2
        self.assertEqual(compare_first_actions(before), dict(compared=1, max_abs=0.))
        group["general"]["score"][1] = 0.3
        with self.assertRaisesRegex(ValueError, "utilities"):
            compare_first_actions(before)
        group["general"]["score"][1] = 0.
        group["once"]["chosen"] = 1
        with self.assertRaisesRegex(ValueError, "Once"):
            compare_first_actions(before)

    def test_panel_hash_alone_does_not_replace_matching_each_request(self):
        from evaluation.evidence import check_rows
        rows = panel()
        index = {("mixed", b, 0): (f"sample{b}", "mixed", 10) for b in range(12)}
        check_rows(rows, "mixed", SELECTED, index)
        index["mixed", 3, 0] = ("other", "mixed", 10)
        with self.assertRaisesRegex(ValueError, "Unexpected mixed"):
            check_rows(rows, "mixed", SELECTED, index)
