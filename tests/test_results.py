"""Replay the released evidence offline. No model downloads or training are involved."""
from contextlib import redirect_stdout
import io
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from evaluation.analyze import analyze
from evaluation.design import ROOT, read, sha
from evaluation.publish import chart, measurements
from evaluation.reproduce import STAGES

RESULTS = ROOT / "results"
DATA = RESULTS / "data"


class ResultsTest(unittest.TestCase):
    def test_held_out_runs_used_settings_locked_before_testing(self):
        fixed = read(RESULTS / "locked.json")
        self.assertEqual(fixed["protocol_sha256"], sha(ROOT / "evaluation/protocol.md"))
        self.assertEqual(fixed["vocabularies_manifest_sha256"],
                         sha(ROOT / "models/qwen/vocabularies/manifest.json"))
        self.assertEqual(fixed["model_sha256"], sha(DATA / "train/model.json"))
        self.assertEqual(fixed["selection_sha256"], sha(DATA / "calibrate/selection.json"))
        self.assertEqual(fixed["weights_sha256"], sha(ROOT / "models/qwen/router/router.bin"))
        self.assertEqual(fixed["policy"], read(DATA / "train/model.json")["policy"])
        self.assertEqual(fixed["selected"], read(DATA / "calibrate/selection.json")["selected"])
        for split in ("test", "mixed"):
            path = DATA / split / "stage.json"
            self.assertEqual(fixed[split]["stage_sha256"], sha(path))
            for key in ("requests", "modes", "inputs"):
                self.assertEqual(fixed[split][key], read(path)[key])

    def test_run_manifest_and_router_are_complete(self):
        manifest = read(RESULTS / "runs.json")
        self.assertEqual(set(manifest), set(STAGES))
        for stage, record in manifest.items():
            with self.subTest(stage=stage):
                path = DATA / stage
                info = read(path / "provenance.json")
                self.assertEqual(record["status"], "done")
                self.assertEqual(record["completed"], info["config"]["requests"])
                self.assertEqual(record["commit"], info["revision"])
                self.assertEqual(record["run"], info["run"])
                self.assertEqual(record["sha256"], {f.name: sha(f) for f in path.iterdir() if f.is_file()})
        model = read(DATA / "train/model.json")
        policy = ROOT / "models/qwen/router"
        self.assertEqual(model, read(policy / "model.json"))
        self.assertEqual(model["weights_sha256"], sha(policy / "router.bin"))
        self.assertEqual(read(DATA / "train/validation.json")["disagreements"], 0)
        self.assertEqual(read(DATA / "verify/verification.json")["cpu_mismatches"], 0)

    def test_recompute_paired_estimates_and_routing(self):
        summary = read(RESULTS / "summary.json")
        with TemporaryDirectory() as work, redirect_stdout(io.StringIO()):
            found = analyze(DATA, Path(work), Path(work), ("test", "mixed"), timing_only=True)
        for key in ("seed", "resamples", "selected", "policy"):
            self.assertEqual(found[key], summary[key])
        self.assertEqual(found["calibration"]["routing"], summary["calibration"]["routing"])
        for split in ("test", "mixed"):
            with self.subTest(split=split):
                for key in ("routing", "families", "first_decisions"):
                    self.assertEqual(found[split][key], summary[split][key])
                for name, stats in found[split]["methods"].items():
                    expected = summary[split]["methods"][name]
                    for key in ("tps", "counted_tokens", "decode_s", "mismatched_ids", "mismatched_stops"):
                        self.assertEqual(stats[key], expected[key])
                pairs = zip(found[split]["contrasts"], summary[split]["contrasts"], strict=True)
                for actual, expected in pairs:
                    for key in ("candidate", "reference", "wins"):
                        self.assertEqual(actual[key], expected[key])
                    self.assertAlmostEqual(actual["delta_pct"], expected["delta_pct"], places=8)
                    for a, b in zip(actual["ci95_pct"], expected["ci95_pct"], strict=True):
                        self.assertAlmostEqual(a, b, places=8)

    def test_tables_and_svg_use_the_audited_summary(self):
        data = read(RESULTS / "summary.json")
        self.assertEqual(chart(data), (RESULTS / "task-speed.svg").read_text())
        self.assertEqual(measurements(data), (RESULTS / "measurements.md").read_text())
