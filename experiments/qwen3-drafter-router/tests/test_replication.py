import itertools
from collections import Counter
import unittest

import numpy as np

from analyze import effects, resampling
from audit import expected_jobs
from evidence import DATA, check_replication, read


class Replication(unittest.TestCase):
    def setUp(self):
        self.panel = check_replication()
        self.clusters = {int(r["block"]): int(r["cluster"]) for r in self.panel}

    def test_schedule(self):
        modes = read(DATA / "test/stage.json")["modes"]
        jobs = list(expected_jobs("replication", modes, self.panel))
        self.assertEqual(len(jobs), 3600)
        first = Counter()
        for b in range(30):
            orders = [[m for rep, block, m, pos, *_ in jobs if (rep, block, pos) == (p, b, 0)]
                      for p in (0, 1)]
            self.assertEqual(orders[0], orders[1][::-1])
            first[orders[0][0]] += 1
        self.assertEqual(first, dict.fromkeys(modes, 5))

    def test_all_resamples(self):
        draws = resampling(self.clusters)
        self.assertEqual(draws.shape, (6**6, 6))
        np.testing.assert_array_equal(draws.sum(0), np.full(6, 6**6))
        self.assertEqual(np.count_nonzero(np.all(draws == 1, axis=1)), 720)
        self.assertEqual(len(set(map(tuple, draws))), 462)
        # Compare with explicit resampling of times, including unequal group sizes.
        a = np.arange(10, 16)
        b = a[::-1]
        def make(times):
            return [dict(block=i, tokens=list(range(i + 2)), timings={"predicted_ms": float(t)})
                    for i, t in enumerate(times)]
        d = effects(dict(adaptive=make(a), base=make(b)), draws)["base"]
        ordered = np.asarray(list(itertools.product(range(6), repeat=6)))
        gains = 100 * (b[ordered].sum(1) / a[ordered].sum(1) - 1)
        np.testing.assert_allclose(d["ci95_pct"], np.quantile(gains, [.025, .975]))
        self.assertAlmostEqual(d["effect_pct"], 0.0)
        self.assertEqual(d["wins"], 3)
