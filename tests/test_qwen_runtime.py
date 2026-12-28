"""Parity of the native Qwen features and retention MLP with independent NumPy calculations."""
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.vocabulary.qwen import pack

N, D = 8315, 2048
DIRECT = [151667, 271, 151668, 271]


@unittest.skipUnless(sys.platform == "darwin", "native policy uses Apple Accelerate")
class NativeQwenTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        temp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(temp.cleanup)
        cls.work = Path(temp.name)
        cls.exe = cls.work / "qwen_policy"
        subprocess.run(["c++", "-std=c++17", "-I", ROOT / "src/qwen", "-framework", "Accelerate",
                        ROOT / "tests/qwen_policy.cpp", "-o", cls.exe], check=True)
        pack(cls.work)

    def prefix(self, prompt, verified, future=()):
        pos = len(prompt) + len(verified) - 1
        fields = [len(prompt), pos, *prompt, *verified, *future]
        data = " ".join(map(str, fields)).encode()
        raw = subprocess.check_output([self.exe, "prefix", self.work], input=data)
        return np.frombuffer(raw, dtype="<f4")

    def test_all_prefix_features_exclude_rejected_suffix(self):
        prompt = [*range(40), *DIRECT]
        verified = [*range(72), 5, 6, 7, 5, 6, 7]
        actual = self.prefix(prompt, verified)
        np.testing.assert_array_equal(actual, self.prefix(prompt, verified, [73594, 151668, 0]))
        with (self.work / "lexicon.bin").open("rb") as stream:
            rank = np.fromfile(stream, dtype="<f8", count=151936)
            rows = np.fromfile(stream, dtype="<f4", count=151936 * 17).reshape(-1, 17)
        last, local = verified[-1], verified[-16:]
        expected = [rank[last], rank[local].mean(), 0, rows[last, 1], rows[local, 1].mean(),
                    rows[last, 4], rows[local, 4].mean()]
        for window in (1, 4, 16, 64):
            expected.extend(rows[verified[-window:]].mean(axis=0))
        expected.extend(rows[prompt].mean(axis=0))
        expected.extend(rows[prompt[-32:]].mean(axis=0))
        expected.extend([np.log(len(verified)), np.log(len(prompt)), 1, 1,
                         np.isin(local, prompt).mean(), len(set(local)) / 16,
                         rank[last] > np.log(32768), rank[local].max(), 1, 1, 0, 1, 0, 0])
        np.testing.assert_allclose(actual, np.asarray(expected, dtype="f"), rtol=2e-6)

    def test_thinking_and_code_fences(self):
        # Qwen tokenizes a triple backtick as 73594 or as 63 + 13874 across tokens.
        for prompt, verified, phase in [
            ([1], [1], 0), ([1], [151668, 1], 1),
            (DIRECT, [1], 1), (DIRECT, [63, 13874], 2), (DIRECT, [63, 13874, 42, 73594], 3),
        ]:
            with self.subTest(verified=verified, phase=phase):
                x = self.prefix(prompt, verified)
                self.assertEqual(x[2], len(verified) == 1)
                np.testing.assert_array_equal(x[-4:], np.eye(4)[phase])

    def test_equal_width_specialists_cannot_be_interchanged(self):
        # A stale lexical mask is otherwise invisible to tensor shape checks.
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp)
            for name in ("lexicon.bin", "fr32.i32", "python.i32", "spanish.i32"):
                (path / name).symlink_to(self.work / name)
            (path / "russian.i32").symlink_to(self.work / "python.i32")
            result = subprocess.run([self.exe, "prefix", path], input=b"1 1 4 5", capture_output=True)
            self.assertEqual(result.returncode, 1)
            self.assertIn(b"Inconsistent Qwen lexicon", result.stderr)

    def test_cost_adjusted_retention_with_restricted_actions(self):
        rng = np.random.default_rng(128)
        x = rng.normal(0, 5, N + D).astype("f")
        mean = rng.normal(0, 1, N).astype("f")
        sd = rng.uniform(.25, 2, N).astype("f")
        scale = rng.uniform(.15, .55, N).astype("f")
        a = rng.normal(0, .01, (N, 64)).astype("f")
        b = rng.normal(0, .1, 64).astype("f")
        c = rng.normal(0, .1, (64, 36)).astype("f")
        d = rng.normal(0, .2, 36).astype("f")
        price, penalty = np.array([12., 9., 7., 8., 7.5]), .15
        weights = self.work / "router.bin"
        with weights.open("wb") as stream:
            stream.write(b"QWNK4v01")
            np.append(price, penalty).astype("<f8").tofile(stream)
            for array in (mean, sd, scale, a, b, c, d):
                array.astype("<f4").tofile(stream)

        z = (np.clip((x[:N] - mean) / sd, -5, 5) * scale).astype("f2").astype("f")
        logits = np.maximum(0, z @ a + b) @ c + d
        prob = 1 / (1 + np.exp(-logits.reshape(9, 4).astype(float)))
        full, miss, rescue = prob[0], prob[1:5], prob[5:]
        expected = 1 + np.vstack([full, full * (1 - miss) + (1 - full) * rescue]).sum(1) - penalty * price
        for fourth_state in (0, 100):
            x[N:] = fourth_state
            raw = subprocess.check_output([self.exe, "policy", weights], input=x.tobytes())
            for row, (start, end) in zip(np.frombuffer(raw, "<f4").reshape(3, 6), [(0, 5), (0, 2), (2, 5)]):
                np.testing.assert_allclose(row[:5], expected, rtol=1e-5, atol=1e-6)
                self.assertEqual(row[5], start + np.argmax(expected[start:end]))
