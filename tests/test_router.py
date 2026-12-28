"""Offline checks for the released feature tables and training labels."""
import json
from pathlib import Path
import sys
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "training"))
from train import targets


class RouterTest(unittest.TestCase):
    def test_only_observable_misses_and_rescues_have_a_training_target(self):
        # Full accepts two. FR32 accepts between one and three tokens.
        y = np.array([[[2, 2], [1, 3], [0, 0], [4, 4], [2, 2]]])
        labels, mask = targets(y)
        np.testing.assert_array_equal(labels[0, :4], [1, 1, 0, 0])
        np.testing.assert_array_equal(mask[0, 4:8], [1, 0, 0, 0])
        np.testing.assert_array_equal(mask[0, 20:24], [0, 0, 0, 1])
        np.testing.assert_array_equal(labels[0, 8:12] * mask[0, 8:12], [1, 1, 0, 0])
        np.testing.assert_array_equal(labels[0, 28:32] * mask[0, 28:32], [0, 0, 1, 1])

    def test_head_order_matches_lexical_features(self):
        models = ROOT / "models"
        vocab = models / "vocabularies"
        policy = json.loads((models / "router/model.json").read_text())["policy"]
        self.assertEqual(policy["heads"], list(range(5)))
        with np.load(vocab / "lexicon.npz") as data:
            masks = data["masks"]
        for index, name in enumerate(("fr32", "russian", "python", "spanish"), 1):
            ids = np.fromfile(vocab / f"{name}.i32", dtype="<i4")
            np.testing.assert_array_equal(np.sort(ids), np.flatnonzero(masks[index]))
