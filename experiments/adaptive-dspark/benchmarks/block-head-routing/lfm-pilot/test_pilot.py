"""Small independent checks for censored labels and pooled-rate decisions."""
import itertools
import unittest

import numpy as np

from pilot import allocate, bounds, optimum


class PilotTests(unittest.TestCase):
    def test_bounds_exhaustive(self):
        # The second-position ranking depends on the first token of that head.
        vocab = range(3)
        orders = list(itertools.permutations(vocab))
        for first, following in itertools.product(orders, itertools.product(orders, repeat=3)):
            top = [first[:2], following[first[0]][:2]]
            for subset in range(1, 8):
                allowed = [subset & (1 << tok) for tok in vocab]
                a = next(tok for tok in first if allowed[tok])
                b = next(tok for tok in following[a] if allowed[tok])
                for truth in itertools.product(vocab, repeat=2):
                    actual = (1 + int(b == truth[1])) if a == truth[0] else 0
                    lo, hi = bounds(top, truth, allowed)
                    self.assertLessEqual(lo, actual)
                    self.assertLessEqual(actual, hi)

    def test_fractional_objective(self):
        cost = np.array([3., 1., 2.])
        progress = np.array([[5, 1, 4], [3, 1, 3], [2, 1, 1], [1, 2, 1]])
        rate, _ = optimum(progress, cost)
        best = max(sum(progress[i, h] for i, h in enumerate(a)) / sum(cost[h] for h in a)
                   for a in itertools.product(range(3), repeat=len(progress)))
        self.assertAlmostEqual(best, rate)

    def test_prefix_budget(self):
        s = np.array([[.9, .8, .8, .5], [.8, .8, .2, .2], [.7, .5, .4, .1]])
        for budget in range(s.size + 1):
            lengths = allocate(s, budget)
            self.assertEqual(int(lengths.sum()), budget)
            actual = sum(row[:l].sum() for row, l in zip(s, lengths))
            self.assertAlmostEqual(actual, sum(sorted(s.flat, reverse=True)[:budget]))


if __name__ == "__main__":
    unittest.main()
