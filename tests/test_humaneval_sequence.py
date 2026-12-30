"""Verify sequencing without creating jobs or connecting to ORX."""
from pathlib import Path
import unittest
from unittest.mock import call, patch

from evaluation.humaneval.sequence import sequence


class SequenceTest(unittest.TestCase):
    def test_existing_lfm_is_collected_without_resubmission(self):
        first, second = {"runId": "Q"}, {"runId": "L"}
        store, dest = Path("cache"), Path("repeat")
        with (patch("evaluation.humaneval.sequence.collect") as collect,
              patch("evaluation.humaneval.sequence.status", return_value=second),
              patch("evaluation.humaneval.sequence.orx") as cli):
            sequence(first, "lfm", store, out=dest)
        cli.assert_not_called()
        self.assertEqual(collect.call_args_list, [
            call(first, store, "Qwen3-1.7B Q8_0", None, dest),
            call(second, store, "LFM2.5-2.6B Q8_0", None, dest),
        ])

    def test_failed_qwen_never_starts_lfm(self):
        with (patch("evaluation.humaneval.sequence.collect", side_effect=RuntimeError("failed")),
              patch("evaluation.humaneval.sequence.orx") as cli):
            with self.assertRaisesRegex(RuntimeError, "failed"):
                sequence({"runId": "Q"}, "lfm", Path("cache"))
        cli.assert_not_called()
