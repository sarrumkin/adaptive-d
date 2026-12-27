"""Small counterexamples to averaging rates and using 1 + accepted/checks as exact throughput."""
import unittest

import numpy as np

from slowdown import MODES, group, measure, paired


def response(name, ids, ms, rounds=0, accepted=0):
    return dict(id=name, rep=0, tokens=ids, stop="eos",
                timings=dict(predicted_ms=ms, draft_rounds=rounds, draft_n=rounds,
                             draft_n_accepted=accepted))


class DrafterCosts(unittest.TestCase):
    def test_pooled_cost_and_final_eos(self):
        # The first response ends with accepted EOS. No extra bonus token was emitted.
        draft = [response("a", [8, 2], 20, 1, 1), response("b", [8, 3, 5, 2], 30, 2, 1)]
        ar = [response("b", [8, 3, 5, 2], 35), response("a", [8, 2], 5)]
        cost = measure(draft, ar)
        self.assertAlmostEqual(cost["tps"], 80)
        self.assertAlmostEqual(cost["seconds_vs_ar"], .010)
        self.assertAlmostEqual(cost["tokens_per_round"], 4/3)
        self.assertAlmostEqual(cost["required_per_round"], 5/3)
        self.assertEqual(cost["id_diff"], 0)

    def test_coverage_counts_positions_not_distinct_ids(self):
        mask = np.array([0, 0, 0, 1], dtype=bool)
        rows = [dict(response("a", [3, 3, 3, 2], 30), mode=m) for m in MODES]
        result = group(rows, mask)
        self.assertEqual(result["eagle_coverage"]["available"], 2)
        self.assertEqual(result["eagle_coverage"]["total"], 3)

    def test_pairing_rejects_repeated_or_missing_passes(self):
        a = response("a", [1, 2], 12)
        b = dict(a, rep=1)
        with self.assertRaises(AssertionError):
            paired([a, a], [a, b])
        with self.assertRaises(AssertionError):
            paired([a], [b])
