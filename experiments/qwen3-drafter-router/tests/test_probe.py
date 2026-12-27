"""Guard against attributing a changed or truncated output to a near tie."""
import unittest
from probe import top


class ProbabilityRows(unittest.TestCase):
    def test_candidate_gap(self):
        row = dict(tokens=[91], top=[[[91, -.55], [22, -.59], [12, -9.1]]])
        result = top(row, 0)
        self.assertAlmostEqual(result["gap"], .04)
        self.assertTrue(result["is_top"])
        self.assertIsNone(top(row, None))
        self.assertIsNone(top(row, 1))
        self.assertIsNone(top(dict(top=[None]), 0))
        row["tokens"] = [22]
        self.assertFalse(top(row, 0)["is_top"])

    def test_reject_unsorted(self):
        row = dict(tokens=[9], top=[[[9, -1.], [1, -.9], [2, -2.]]])
        with self.assertRaises(AssertionError):
            top(row, 0)
