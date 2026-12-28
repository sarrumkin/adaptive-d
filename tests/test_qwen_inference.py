"""Optional Metal regression against an ORX development prompt and its greedy AR output."""
from itertools import pairwise
import re
import unittest
import zipfile

import numpy as np

from evaluation.analyze import responses
from evaluation.design import DEV, ROOT
from evaluation.traces import EVENT, HEADS
from scripts.qwen import generate, MAIN

WORK = ROOT / "build/qwen"
DATA = ROOT / "results/data"
BUILT = (WORK / "metal/bin/llama-server").exists() and all((WORK / "models" / f).exists() for f in MAIN)


@unittest.skipUnless(BUILT, "build the Qwen server and prepare both models first")
class QwenInferenceTest(unittest.TestCase):
    def test_decisions_and_verification_limits(self):
        # The Python prompt is an independent development check used before either test panel.
        i = 2
        ar = next(r for r in responses(DATA, "verify")[0] if r["mode"] == "ar" and r["position"] == i)
        debug = next(r for r in responses(DATA, "train")[0] if r["split"] == "dev" and r["position"] == i)
        self.assertEqual((ar["id"], debug["id"]), (f"dev/{i}", f"dev/{i}"))
        with zipfile.ZipFile(DATA / "train/rounds.zip") as archive:
            stream = np.frombuffer(archive.read(debug["tag"] + ".events"), dtype=EVENT)
        expected = [(int(e["pos"]), HEADS[e["chosen"]], 4) for e in stream if e["request"] == i+1]
        self.assertTrue(expected)
        for length in (4, 2):
            with self.subTest(length=length):
                options = {} if length == 4 else {"verification": "l2"}
                result, trace = generate(WORK, DEV[i], limit=128, trace=True, **options)
                decisions = []
                for item in trace:
                    m = re.fullmatch(r"adaptive pos=(\d+) head=(\w+) L=(\d+)", item)
                    self.assertIsNotNone(m, item)
                    decisions.append((int(m[1]), m[2], int(m[3])))
                self.assertEqual(result["tokens"], ar["tokens"])
                self.assertEqual(result["stop_type"], ar["stop"])
                self.assertEqual(result["timings"]["draft_max_actual"], length)
                self.assertEqual(len(decisions), result["timings"]["draft_rounds"])
                self.assertEqual(decisions[0][:2], expected[0][:2])
                self.assertTrue(all(h in HEADS and n == length for _, h, n in decisions))
                self.assertTrue(all(1 <= b[0]-a[0] <= length+1 for a, b in pairwise(decisions)))
                if length == 4:
                    self.assertEqual(decisions, expected)
