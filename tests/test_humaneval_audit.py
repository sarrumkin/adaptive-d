"""Independent checks for archived events and the descriptive retry analysis."""
from pathlib import Path
import struct
import unittest

from evaluation.design import ROOT, read
from evaluation.humaneval.audit import check_assets, check_lfm_events, sensitivity
from evaluation.humaneval.panel import index, in_panel
from evaluation.humaneval.results import records


class AuditTest(unittest.TestCase):
    def test_locked_qwen_policy(self):
        state = read(ROOT / "results/humaneval/qwen/provenance.json")
        check_assets(state)
        state["assets"]["policy"]["lambda"] = 0
        with self.assertRaises(AssertionError):
            check_assets(state)

    def test_select_whole_retried_blocks_in_both_passes(self):
        path = Path(__file__).resolve().parents[1] / "results/humaneval/qwen-pass1/responses.jsonl.gz"
        rows = records(path)
        # Simulate the reversed pass with identical times to check grouping and exclusions.
        rows = rows + [dict(r, rep=1, tag=r["tag"].replace("-p0-", "-p1-").replace("-a1", "-a0"))
                       for r in rows]
        ids = {p["id"] for p in index() if in_panel(p["history"], "heldout")}
        result = sensitivity(rows, ids, "fr32")
        self.assertEqual(result["omitted_blocks"], [6])
        self.assertEqual(result["remaining_blocks"], 15)
        self.assertEqual(result["tasks"], sum(int(p["block"]) != 6 and p["id"] in ids for p in index()))
        effect = result["contrasts"]["fr32"]
        self.assertEqual(effect["blocks"], 15)
        self.assertAlmostEqual(effect["delta_pct"], effect["by_pass_pct"][0])
        self.assertAlmostEqual(effect["delta_pct"], effect["by_pass_pct"][1])

    def test_reconstruct_lfm_accepted_prefix(self):
        rows = [dict(heads=[1, 0], timings=dict(prompt_n=4, draft_n=6), tokens=[5, 6, 8, 9])]
        data = (struct.pack("<9i", 0, 4, 1, 5, 4, 6, 8, 10, 11)
                + struct.pack("<9i", 0, 7, 0, 9, 2, 1, 2, 3, 4))
        vocabulary = [range(128000), {6, 8, 10, 11}]
        check_lfm_events(data, rows, vocabulary)
        with self.assertRaises(AssertionError):
            check_lfm_events(data, rows, [range(128000), {6, 8, 10}])
        rows[0]["tokens"][2] = 9
        with self.assertRaises(AssertionError):
            check_lfm_events(data, rows, vocabulary)
