"""Small controlled replay examples. These require no model or inference library."""
import unittest
import numpy as np

from target_replay import grouping, history, select
from traces import EVENT


class Verification(unittest.TestCase):
    def setUp(self):
        self.row = dict(tokens=[7, 9, 3, 5, 6, 1], timings=dict(prompt_n=40, draft_n=8))
        self.ev = np.zeros(2, dtype=EVENT)
        self.ev["pos"] = [40, 42]
        self.ev["anchor"] = [7, 3]
        self.ev["chosen"] = [2, 1]
        self.ev[0]["ids"][2] = [9, 4, 8, 8]
        self.ev[1]["ids"][1] = [5, 6, 1, 0]

    def test_round_boundaries(self):
        self.assertIsNone(history(self.row, self.ev, 0))
        self.assertEqual(history(self.row, self.ev, 2), [[2, [7, 9, 4, 8, 8]]])
        self.assertEqual(history(self.row, self.ev, 3)[-1], [1, [3, 5, 6, 1, 0]])
        self.assertIsNone(history(self.row, self.ev, 8))

    def test_factors_do_not_modify_the_kept_prefix(self):
        chunks = history(self.row, self.ev, 5)
        self.assertEqual(grouping(chunks, "SS"), [[1, [t]] for t in (7, 9, 3, 5, 6)])
        self.assertEqual(grouping(chunks, "SG"), [[1, [7]], [1, [9]], chunks[1]])
        self.assertEqual(grouping(chunks, "GS"), [chunks[0], [1, [3]], [1, [5]], [1, [6]]])
        self.assertEqual(grouping(chunks, "GG"), chunks)
        self.assertEqual(grouping(chunks, "GG_alt")[-1], [3, [3, 5, 6, 2, 1]])
        self.assertEqual(chunks[-1][-1], [3, 5, 6, 1, 0])

    def test_recorded_calibration_mismatch(self):
        manifest = select([{"split": "cal", "id": "mgsm-ja/131"}])
        self.assertEqual(manifest["exclusions"], [])
        a, b = manifest["cases"]
        self.assertEqual((a["index"], a["ar"], a["draft"]), (80, 16, 5373))
        self.assertEqual(b["index"], 79)
        self.assertEqual(b["ar"], b["draft"])
