"""Replay the released evidence offline. No model downloads or training are involved."""
from contextlib import redirect_stdout
import io
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from evaluation.analyze import analyze, responses, rounds_for
from evaluation.comparisons import totals
from evaluation.design import ROOT, read, sha
from evaluation.publish import chart, measurements
from evaluation.reproduce import STAGES
from evaluation.subset import report, split_test
from evaluation.traces import vocabulary_ids
from src import QWEN_ARTIFACTS, QWEN_SRC

RESULTS = ROOT / "results"
DATA = RESULTS / "data"


class ResultsTest(unittest.TestCase):
    def test_native_router_matches_the_sources_used_for_each_stage(self):
        sources = {f"patched/src/{path.name}": sha(path)
                   for path in (QWEN_SRC / "router").glob("qrouter*") if path.is_file()}
        self.assertTrue(sources)
        for stage in STAGES:
            with self.subTest(stage=stage):
                hashes = read(DATA / stage / "provenance.json")["input_hashes"]
                recorded = {k: v for k, v in hashes.items() if k.startswith("patched/src/qrouter")}
                self.assertEqual(sources, recorded)

    def test_held_out_runs_used_settings_locked_before_testing(self):
        fixed = read(RESULTS / "locked.json")
        self.assertEqual(fixed["protocol_sha256"], sha(ROOT / "evaluation/protocol.md"))
        self.assertEqual(fixed["vocabularies_manifest_sha256"],
                         sha(QWEN_ARTIFACTS / "vocabularies/manifest.json"))
        self.assertEqual(fixed["model_sha256"], sha(DATA / "train/model.json"))
        self.assertEqual(fixed["selection_sha256"], sha(DATA / "calibrate/selection.json"))
        self.assertEqual(fixed["weights_sha256"], sha(QWEN_ARTIFACTS / "router/router.bin"))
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
        policy = QWEN_ARTIFACTS / "router"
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

    def test_subset_preserves_both_passes_and_all_questions(self):
        rows, _ = responses(DATA, "test")
        selected = read(RESULTS / "locked.json")["selected"]
        kept, omitted = split_test(rows, selected)
        full = read(RESULTS / "summary.json")["test"]["methods"]
        self.assertEqual(kept.keys(), full.keys())
        for mode, sample in kept.items():
            with self.subTest(mode=mode):
                self.assertEqual(len(sample), 216)
                self.assertEqual(len(omitted[mode]), 24)
                self.assertEqual(sum(r["id"].startswith("xquad-de/") for r in sample), 24)
                self.assertEqual(sum(r["family"] == "qa" for r in sample), 48)
                self.assertTrue(all(r["id"].startswith("flores-es-de/") for r in omitted[mode]))
                ids, seconds = totals(sample + omitted[mode])
                self.assertEqual(ids, full[mode]["counted_tokens"])
                self.assertAlmostEqual(seconds, full[mode]["decode_s"])
        with self.assertRaisesRegex(ValueError, "Incomplete panel"):
            split_test(rows[:-1], selected)
        # A complete design can still be missing the intended translation direction.
        wrong = [dict(r, id=r["id"].replace("flores-es-de/", "flores-es-fr/")) for r in rows]
        with self.assertRaisesRegex(ValueError, "one Spanish-to-German"):
            split_test(wrong, selected)

    def test_subset_tables_and_summary_rates(self):
        rendered = report()
        self.assertEqual(rendered, (RESULTS / "subset.md").read_text())
        self.assertIn("| Round vs n-gram (2, 4) | +1.78% | -1.90 to +5.82 | 7/12 |", rendered)
        self.assertIn("| Round vs FR32 | +5.64% | +4.29 to +6.94 | 12/12 |", rendered)
        self.assertIn("| Russian | 12 | 77.23 | 88.97 | 115.63 |", rendered)
        self.assertIn("| Both | 24 | 77.44 | 90.91 | 121.40 |", rendered)
        # The overview quotes the earlier FR32 control, but ranks the drafters
        # and n-gram using the joint measurements checked in test_avr.py.
        overview = (ROOT / "README.md").read_text()
        for value in ("98.37", "93.12", "5.64%"):
            self.assertIn(value, overview)
        for filename, decimal in (("CHANGELOG.md", "."), ("results/README.md", ","),
                                  ("versions/v2.0/README.md", ",")):
            text = (ROOT / filename).read_text()
            with self.subTest(document=filename):
                for value in ("98.37", "96.65", "93.12", "1.78%", "5.64%"):
                    self.assertIn(value.replace(".", decimal), text)

    def test_paper_example_replays_from_the_first_mixed_prompt(self):
        rows, servers = responses(DATA, "mixed")
        first = next(r for r in rows if r["rep"] == r["block"] == 0 and r["mode"] == "round")
        self.assertEqual(first["id"], "mixed-ru/count_restarts")
        policy = read(RESULTS / "locked.json")["policy"]
        vocab = vocabulary_ids(QWEN_ARTIFACTS)
        events = [event for _, event in rounds_for(DATA, "mixed", [first], servers, vocab, policy)]
        self.assertEqual(len(events), 196)
        switches = sum(a["head"] != b["head"] for a, b in zip(events, events[1:]))
        self.assertEqual(switches, 82)
        # Half-open spans from the original output IDs, including the code fences.
        for start, end, head, hits, total in ((0, 88, "russian", 52, 58),
                                             (88, 171, "python", 15, 30),
                                             (171, 406, "russian", 57, 108)):
            heads = [e["head"] for e in events if start <= e["anchor"] + 1 < end]
            self.assertEqual((heads.count(head), len(heads)), (hits, total))
        for i, anchor, head, predicted, actual in (
                (35, 46, "russian", 0.17, 0), (65, 101, "python", 3.52, 4),
                (68, 110, "python", 3.99, 4), (86, 165, "python", 1.88, 0),
                (127, 251, "russian", 1.15, 1)):
            event = events[i]
            self.assertEqual((event["anchor"], event["head"], event["accepted"]), (anchor, head, actual))
            self.assertEqual(round(event["expected"], 2), predicted)
