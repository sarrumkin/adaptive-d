"""Independent paired resampling without calling any of the experiment's analysis functions."""
import csv
import gzip
import itertools
import json
from pathlib import Path
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[1]


def read(path):
    return json.loads((ROOT / path).read_bytes())


class ArchivedComparisons(unittest.TestCase):
    def estimates(self, part, inputs, groups, count):
        modes = read(f"data/{part}/stage.json")["modes"]
        directory = "analysis/" + ("replication/" if part == "replication" else "")
        estimates = read(directory + "summary.json")
        with gzip.open(ROOT / f"data/{part}/responses.jsonl.gz", "rt") as source:
            measured = [json.loads(line) for line in source]
        index = {(r["id"], r["rep"], r["mode"]): r for r in measured}
        self.assertEqual(len(measured), count * 2 * len(modes))
        self.assertEqual(len(index), len(measured))
        with (ROOT / "data" / inputs).open() as panel:
            rows = [r for r in csv.DictReader(panel, delimiter="\t") if r["split"] == part]
        self.assertEqual(len(rows), count)
        # Accumulate by actual group membership in the manifest, not by resampling weights.
        stats = np.zeros((len(modes), groups, 2))
        for i, mode in enumerate(modes):
            elapsed, id_errors, stop_errors = [], 0, 0
            for row, p in itertools.product(rows, (0, 1)):
                ident = row["id"]
                result, ref = index[ident, p, mode], index[ident, p, "ar"]
                self.assertEqual(result["block"], int(row["block"]))
                self.assertEqual(result["position"], int(row["position"]))
                self.assertEqual(result["timings"]["prompt_n"], int(row["input_tokens"]))
                self.assertEqual(result["timings"]["predicted_n"], len(result["tokens"]))
                unit = int(row.get("cluster", row["block"]))
                stats[i, unit, 0] += result["timings"]["predicted_n"] - 1
                stats[i, unit, 1] += result["timings"]["predicted_ms"] / 1000
                elapsed.append(result["wall_s"])
                id_errors += result["tokens"] != ref["tokens"]
                stop_errors += result["stop"] != ref["stop"]
            record = estimates["methods"][mode]
            self.assertEqual(record["token_mismatches"], id_errors)
            self.assertEqual(record["stop_mismatches"], stop_errors)
            steps, seconds = stats[i].sum(axis=0)
            self.assertAlmostEqual(steps / seconds, record["tps"], places=10)
            self.assertAlmostEqual(sum(elapsed)/(2*count), record["mean_wall_s"], places=10)
        if part == "test":
            sampled = np.random.default_rng(20261227).integers(0, groups, (50000, groups))
        else:
            sampled = np.indices((groups,)*groups).reshape(groups, -1).T
        # Construct each bootstrap sequence explicitly, retaining duplicate groups.
        def rates(i):
            tokens, seconds = stats[i][sampled].sum(axis=1).T
            return tokens / seconds
        router = rates(modes.index("adaptive"))
        for i, mode in enumerate(modes[:-1]):
            observed = 100 * (router / rates(i) - 1)
            endpoints = np.percentile(observed, [2.5, 97.5, 0.5, 99.5])
            pair = estimates["comparison"][mode]
            np.testing.assert_allclose(endpoints, pair["ci95_pct"] + pair["ci99_pct"],
                                       atol=1e-10, rtol=0)

    def test_primary_panel(self):
        self.estimates("test", "panel.tsv", 12, 120)

    def test_fresh_panel(self):
        self.estimates("replication", "replication.tsv", 6, 300)
