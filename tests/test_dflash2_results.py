"""Audit published DFlash2 results from saved observations, without a model server."""
from collections import defaultdict
import gzip
import json
from math import fsum
import unittest

import numpy as np

from evaluation.design import read
from evaluation.dflash2.design import POLICY
from evaluation.dflash2.replay import RESULTS, replay
from evaluation.dflash2.report import render


class DFlash2ResultsTest(unittest.TestCase):
    def test_published_tables_and_measurement_lineage(self):
        computed = replay()
        self.assertEqual(computed, read(RESULTS / "summary.json"))
        self.assertEqual(render(computed), (RESULTS / "measurements.md").read_text())
        self.assertEqual({name: panel["prompts"] for name, panel in computed["panels"].items()},
                         dict(test=120, subset108=108, mixed=12,
                              python_heldout=134, python_all=164, python_unseen=68))
        self.assertEqual(set(read(RESULTS / "runs.json")), {"pilot", "learn", "main", "python"})
        self.assertEqual(computed["selected"], read(POLICY / "locked.json")["selected"])
        for panel in computed["panels"].values():
            for metrics in panel["methods"].values():
                self.assertEqual(metrics["responses"], 2 * panel["prompts"])
                self.assertEqual(metrics["mismatched_pairs"], 0)
                self.assertEqual(metrics["differences"], [])

    def test_independent_estimate_when_all_tokens_match(self):
        # With token parity every throughput ratio reduces to the inverse
        # ratio of pooled latencies. This calculation never calls paired().
        with gzip.open(RESULTS / "data/test/responses.jsonl.gz", "rt") as stream:
            rows = list(map(json.loads, stream))
        self.assertEqual(len(rows), 3600)
        ar = {(r["id"], r["rep"]): (r["tokens"], r["stop"]) for r in rows if r["mode"] == "ar"}
        self.assertEqual(len(ar), 240)
        by_method = defaultdict(lambda: defaultdict(list))
        for r in rows:
            self.assertEqual((r["tokens"], r["stop"]), ar[r["id"], r["rep"]])
            by_method[r["mode"]][r["block"]].append(r["timings"]["predicted_ms"])
        weights = np.random.default_rng(20261228).multinomial(12, [1/12]*12, size=50_000)
        timing = {m: np.asarray([fsum(blocks[i]) for i in range(12)]) for m, blocks in by_method.items()}
        expected = read(RESULTS / "summary.json")["panels"]["test"]["comparisons"]
        for i, (a, b) in enumerate([("fr32", "full"), ("round", "fr32"), ("round", "once"),
                                    ("round", "dflash2-4"), ("round", "dspark_round")], 1):
            with self.subTest(hypothesis=i):
                record = expected[f"H{i}"]
                self.assertEqual((record["candidate"], record["reference"]), (a, b))
                estimate = 100 * (fsum(timing[b]) / fsum(timing[a]) - 1)
                draws = 100 * ((weights * timing[b]).sum(1) / (weights * timing[a]).sum(1) - 1)
                self.assertAlmostEqual(estimate, record["delta_pct"], places=9)
                np.testing.assert_allclose(np.percentile(draws, (2.5, 97.5)), record["ci95_pct"],
                                           rtol=0, atol=1e-9)
                self.assertEqual(int((timing[a] < timing[b]).sum()), record["wins"])
                self.assertEqual(record["positive"], i != 5)
                self.assertEqual(record["meets_target"], i in (1, 3, 4))
