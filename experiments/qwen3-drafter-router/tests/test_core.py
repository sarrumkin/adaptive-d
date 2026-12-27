"""Fast invariants, no model files and no server needed."""
from pathlib import Path
import tempfile
import unittest

import numpy as np
from calibrate import candidates, select
from evidence import DATA, check_panel, tps
from labels import prefix_length
from policy import scores, unpack
from traces import EVENT, F, V, buckets, check_trace, histogram


class Contract(unittest.TestCase):
    def test_splits(self):
        check_panel()
        ids = np.fromfile(DATA / "shortlist.i32", "<i4")
        self.assertEqual(len(set(ids)), 32768)
        self.assertTrue(((ids >= 0) & (ids < V)).all())
        b = buckets(ids)
        self.assertEqual(np.bincount(b).tolist(), [256, 3840, 28672, V-32768])
        np.testing.assert_array_equal(histogram([ids[3]], b), np.tile([1, 0, 0, 0], 4))

    def test_censoring(self):
        ids = [8, 3, 5, 1]
        for short in ([], [8], [8, 3], [8, 3, 5]):
            self.assertEqual(prefix_length(ids, short), -1)
        for i in range(4):
            self.assertEqual(prefix_length(ids, ids[:i]+[0]), i)
        self.assertEqual(prefix_length(ids, ids+[2]), 4)

    def test_pooled_denominator(self):
        rows = [dict(tokens=[1, 2], timings={"predicted_ms": 100}),
                dict(tokens=[1, 2, 3, 4], timings={"predicted_ms": 1000}),
                dict(tokens=[1], timings={"predicted_ms": 1})]
        self.assertAlmostEqual(tps(rows), 4/1.101)

    def test_ties_and_prices(self):
        rows = []
        for m in candidates():
            k = 0 if m == "ar" else 4 if m.startswith("fixed-") else int(m.split("-")[-1])
            t = dict(predicted_ms=60, draft_rounds=3, draft_n=3*k, draft_n_accepted=int(k > 0),
                     draft_max_actual=k)
            rows.extend(dict(id=i, mode=m, tokens=[1, 2, 3, 4], stop="eos", timings=t)
                        for i in range(60))
        result = select(rows)
        self.assertEqual(result["test_modes"],
                         ["ar", "dspark-1", "dflash2-1", "eagle3-1", "fixed-4096", "adaptive"])
        np.testing.assert_allclose(result["cost_s"], [0.02]*3)

    def test_reject_inactive_head(self):
        trace = np.zeros(1, dtype=EVENT)
        trace["anchor"] = 4
        trace["pos"] = 5
        trace["ids"] = -1
        trace["ids"][:, 0] = 2
        response = dict(tokens=[4, 5], timings={"prompt_n": 5, "draft_rounds": 1})
        check_trace(trace, "fixed-4096", [response], np.arange(32768))
        trace["ids"][:, 1] = 2
        with self.assertRaises(AssertionError):
            check_trace(trace, "fixed-4096", [response], np.arange(32768))

    def test_synthetic_policy(self):
        # Constant predictions, correct price and clipping, then corrupt the file.
        with tempfile.TemporaryDirectory() as work:
            path = Path(work) / "policy.bin"
            with path.open("wb") as stream:
                np.asarray([170401, F, 1, 3], "<i4").tofile(stream)
                for data in [np.zeros(F), np.ones(F), np.zeros(F), [0], [0, 0, 0],
                             [-1, 2, 5], [0.01, 0.02, 0.05]]:
                    np.asarray(data, "<f4").tofile(stream)
            s = scores(unpack(path), np.zeros((1, F), np.float32))
            np.testing.assert_allclose(s, [[100, 150, 100]], atol=1e-4)
            self.assertEqual(int(s.argmax()), 1)
            with path.open("ab") as stream:
                stream.write(b"x")
            with self.assertRaises(AssertionError):
                unpack(path)


if __name__ == "__main__":
    unittest.main()
