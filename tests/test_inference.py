"""Optional Metal regression against the original single-slot K4 engine (b395dd3554)."""
import contextlib
import io
import json
from pathlib import Path
import re
import unittest

from scripts.assets import BUNDLE, SERVER
from scripts.run import generate, server

ROOT = Path(__file__).resolve().parents[1]


@unittest.skipUnless(BUNDLE.exists() and SERVER.exists(), "build the server and prepare the models first")
class InferenceTest(unittest.TestCase):
    def test_round_decisions_and_output(self):
        fixture = json.loads((ROOT / "tests/rounds.json").read_text())
        self.assertEqual(set(fixture["rounds"]), {"l4", "l2"})
        for mode, expected in fixture["rounds"].items():
            with self.subTest(mode=mode):
                trace = io.StringIO()
                with contextlib.redirect_stderr(trace), server(mode, trace=True) as api:
                    result = generate(api, fixture["prompt"], fixture["limit"])
                trace_rows = re.findall(r"adaptive pos=(\d+) head=(\w+) L=(\d+)", trace.getvalue())
                actual = [[int(pos), head, int(length)] for pos, head, length in trace_rows]
                self.assertEqual(actual, expected)
                self.assertEqual(result["tokens"], fixture["tokens"])
                self.assertEqual(result["stop_type"], fixture["stop"])
