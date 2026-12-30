"""Optional Metal regression against an ORX development prompt and its greedy AR output."""
from itertools import pairwise
from pathlib import Path
import re
import tempfile
import unittest
import zipfile

import numpy as np

from evaluation.analyze import responses
from evaluation.design import DEV, DSPARK_RESULTS, ROOT
from evaluation.traces import EVENT, HEADS
from scripts.qwen import generate, MAIN, validate_runtime
from src.qwen_routers import ROUTERS

WORK = ROOT / "build/qwen"
DATA = DSPARK_RESULTS / "data"
BUILT = (WORK / "metal/bin/llama-server").exists() and all((WORK / "models" / f).exists() for f in MAIN)


class QwenSetupTest(unittest.TestCase):
    def test_missing_model_instructions_keep_selected_drafter_and_work_directory(self):
        with tempfile.TemporaryDirectory() as tmp:
            work = Path(tmp) / "custom build"
            for name in ("metal/bin/llama-server", "patched/src/qrouter-dflash2.h"):
                (work / name).parent.mkdir(parents=True)
                (work / name).touch()
            for drafter in ROUTERS:
                with self.subTest(drafter=drafter):
                    with self.assertRaises(FileNotFoundError) as err:
                        validate_runtime(work, "round", drafter)
                    self.assertIn(f"--drafter {drafter} --work '{work}' prepare --download",
                                  str(err.exception))

    def test_router_headers_match_their_drafters(self):
        self.assertNotEqual(ROUTERS["dspark"].magic, ROUTERS["dflash2"].magic)
        for drafter, spec in ROUTERS.items():
            with self.subTest(drafter=drafter):
                with (spec.directory / "router.bin").open("rb") as stream:
                    self.assertEqual(stream.read(8), spec.magic)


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
