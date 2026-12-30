"""Reproduce the two additional experiments from the archived responses."""
import gzip
import hashlib
import json
import re
import unittest

from evaluation.design import ROOT
from evaluation.engine import tps
from paper import avr, panels


class AVRTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        summary = json.loads((panels.DATA.parent / "summary.json").read_bytes())
        qwen, lfm, *_ = panels.panels(summary)
        cls.values = avr.values(qwen, lfm)

    def test_evidence_matches_source_digests(self):
        evidence = panels.LFM.parent
        doc = (evidence / "README.md").read_text(encoding="utf-8")
        files = re.findall(r"\]\(([^)]+)\) \| [^\n]*?([a-f0-9]{64})", doc)
        expected = [panels.LFM, avr.human.INDEX, avr.LFM_INDEX]
        expected.extend(folder / "responses.jsonl.gz" for folder in avr.RUNS.values())
        self.assertCountEqual([(evidence / name).resolve() for name, _ in files], expected)
        for name, digest in files:
            with self.subTest(file=name):
                self.assertEqual(hashlib.sha256((evidence / name).read_bytes()).hexdigest(), digest)

    def test_readme_uses_the_two_joint_qwen_runs(self):
        # A separate DSpark run supplies fixed controls in the paper. Keep
        # every headline comparison on the jointly measured methods.
        readme = (ROOT / "README.md").read_text(encoding="utf-8").replace("**", "")
        for split, column in (("test", 0), ("humaneval", 1)):
            methods, _ = avr.load(split)
            for mode in ("Ar", "Ngram", "Eagle", "Ds", "Df", "Ads", "Adf"):
                with self.subTest(split=split, method=mode):
                    rows = methods[mode]
                    if split == "test":
                        rows = [r for r in rows if not panels.german(r)]
                    label = avr.QWEN_ROWS[mode]
                    match = re.search(rf"^\| {re.escape(label)} \| ([\d.]+) \| ([\d.]+) \|$",
                                      readme, re.MULTILINE)
                    self.assertIsNotNone(match)
                    self.assertEqual(match.groups()[column], f"{tps(rows):.2f}")

    def test_transfer_contrasts(self):
        for name, expected in {
            "avAllAdfVsFixed": ("2.64", "1.68", "3.59"),
            "avDAdfVsFixed": ("3.37", "2.20", "4.50"),
            "avDAdfVsDf": ("5.92", "5.31", "6.52"),
            "avDAdfVsOnce": ("8.34", "6.10", "10.36"),
            "avDAdfVsGeneral": ("2.09", "1.42", "2.70"),
            "avDSpecialistsVsPython": ("12.30", "10.18", "14.29"),
            "avDAdsVsDs": ("25.39", "24.31", "26.46"),
            "avDAdsVsAdf": ("4.73", "3.63", "5.88"),
            "avDAdsVsAr": ("25.84", "23.22", "28.35"),
            "avDAdsVsEagle": ("36.45", "34.65", "38.16"),
            "avDAdsVsNgram": ("1.26", "-2.29", "5.19"),
            "avMixedAdfVsOnce": ("2.61", "1.57", "3.84"),
        }.items():
            with self.subTest(contrast=name):
                self.assertEqual(tuple(self.values[name + s] for s in ("", "Low", "High")), expected)
        for split, methods, responses in (("test", 15, 240), ("mixed", 8, 24)):
            rows, _ = avr.load(split)
            self.assertEqual(len(rows), methods)
            for stat in panels.summaries(rows, ar="Ar").values():
                self.assertEqual((stat["responses"], stat["mismatched_pairs"]), (responses, 0))

    def test_qwen_main_rounds_times_and_block_wins(self):
        methods, _ = avr.load("test")
        main = {k: [r for r in rows if not r["id"].startswith("flores-es-de/")]
                for k, rows in methods.items()}
        for name, value in {
            "avDOutputTokens": r"17\,086", "avDExtraRounds": "82",
            "avDSecondsSaved": "10.68", "avDDfSeconds": "191.22",
            "avDAdfSeconds": "180.54", "avDAdsSeconds": "172.38",
        }.items():
            self.assertEqual(self.values[name], value)
        # Each block contains both passes of the same nine retained prompts.
        for block in range(12):
            times = {}
            for mode in ("Ads", "Adf", "Ds", "Df", "Eagle"):
                rows = [r for r in main[mode] if r["block"] == block]
                self.assertEqual(len(rows), 18)
                times[mode] = sum(r["timings"]["predicted_ms"] for r in rows)
            # Outputs are identical to AR, so comparing elapsed times suffices.
            self.assertLess(max(times["Ads"], times["Adf"]),
                            min(times["Ds"], times["Df"], times["Eagle"]), block)

    def test_humaneval_panels_and_leaders(self):
        for name, n, unseen, modes, limited in (("qwen", 134, 68, 9, 53),
                                                ("lfm", 147, 114, 8, 25),
                                                ("humaneval", 134, 68, 10, 53)):
            methods, index = avr.load(name)
            self.assertEqual(len(methods), modes)
            sample = avr.human_sample(methods, index)
            self.assertEqual(sum(r["stop"] == "limit" for r in sample["Ads"]), 2 * limited)
            for panel, size in [(methods, 164), (sample, n),
                                (avr.human_sample(methods, index, unseen=True), unseen)]:
                with self.subTest(series=name, tasks=size):
                    stats = panels.summaries(panel, ar="Ar")
                    self.assertEqual(max(stats, key=lambda m: stats[m]["tps"]), "Ads")
                    for mode, stat in stats.items():
                        self.assertEqual(stat["responses"], 2 * size)
                        self.assertEqual(stat["mismatched_stops"], 0)
                        mismatches = {(d["id"], d["rep"]) for d in stat["differences"]}
                        expected = {("humaneval-py/44", 0), ("humaneval-py/44", 1)}
                        self.assertEqual(mismatches, expected if name == "lfm" and mode != "Ar" else set())

    def test_humaneval_separate_series(self):
        for name, expected in {
            "avQAdsVsDf": ("1.62", "-0.74", "3.83"),
            "avQAdsVsFixed": ("4.29", "1.67", "6.79"),
            "avLAdsVsFull": ("7.08", "6.24", "7.96"),
            "avLAdsVsFixed": ("0.09", "-0.35", "0.55"),
            "avHAdfVsFixed": ("4.83", "3.39", "6.24"),
            "avHAdsVsDf": ("4.06", "2.73", "5.60"),
            "avHAdfVsDf": ("2.96", "2.06", "3.90"),
            "avHAdsVsAdf": ("1.07", "-0.20", "2.50"),
            "avHAdsVsAr": ("115.01", "111.23", "118.86"),
            "avHAdfVsAr": ("112.74", "108.72", "117.19"),
            "avHAllAdsVsDf": ("4.44", "3.34", "5.65"),
            "avHAllAdfVsDf": ("3.25", "2.49", "4.06"),
            "avHAllAdsVsAdf": ("1.15", "0.12", "2.31"),
            "avLAllAdsVsFixed": ("0.10", "-0.32", "0.54"),
        }.items():
            with self.subTest(contrast=name):
                self.assertEqual(tuple(self.values[name + s] for s in ("", "Low", "High")), expected)
        for ref, expected in (("Once", ("3.28", "1.78", "4.85")), ("Python", ("2.55", "2.31", "6.70"))):
            self.assertEqual(tuple(self.values[prefix + "Vs" + ref] for prefix in
                                   ("avQAds", "avLAds", "avHAdf")), expected)

    def test_table_and_text_measurements(self):
        for prefix, expected in {
            "avHAllAds": ("171.74", "3.57", "20.83", "0"),
            "avHAllAdf": ("169.79", "3.73", "22.01", "0"),
            "avLAllAds": ("96.42", "3.75", "38.87", "2"),
            "avDDs": ("79.05", "1.96", "24.83", "0"),
            "avDDf": ("89.35", "2.06", "23.06", "0"),
            "avHDf": ("162.38", "3.80", "23.40", "0"),
        }.items():
            with self.subTest(method=prefix):
                self.assertEqual(tuple(self.values[prefix + s] for s in ("TPS", "Tau", "Ms", "Mismatches")), expected)
        for name, expected in {"avDArTPS": "78.77", "avDEagleTPS": "72.64", "avDNgramTPS": "97.88",
                               "avHAllDfTPS": "164.44", "avLAllFixedTPS": "96.33"}.items():
            self.assertEqual(self.values[name], expected)

    def test_table_cells_use_same_run_ar_and_pooled_draft_counts(self):
        def main(path, modes):
            # Recount the original files independently of the precomputed panel statistics.
            with gzip.open(path) as stream:
                rows = [r for r in map(json.loads, stream) if not r["id"].lower().startswith("flores-es-de/")]
            return {modes[k]: sample for k, sample in panels.groups(rows).items() if k in modes}

        def tps(rows):
            ms = sum(r["timings"]["predicted_ms"] for r in rows)
            return 1000 * sum(len(r["tokens"]) - 1 for r in rows) / ms

        joint = main(avr.RUNS["test"] / "responses.jsonl.gz", dict(avr.NAMES, round="Adf"))
        earlier = main(panels.DATA / "test/responses.jsonl.gz", {"ar": "Ar", "fr32": "Fixed"})
        lfm = main(panels.LFM, avr.LFM_MODES)
        for prefix, methods, controls, labels, size in (
            ("avQwen", joint, earlier, avr.QWEN_ROWS, 108),
            ("avLfm", lfm, None, {m: s for m, s in avr.LFM_ROWS.items() if m != "Ngram"}, 108),
            ("avQwenHuman", avr.load("humaneval")[0], avr.load("qwen")[0], avr.QWEN_ROWS, 164),
            ("avLfmHuman", avr.load("lfm")[0], None, avr.LFM_ROWS, 164),
        ):
            table = self.values[prefix + "Rows"]
            lines = [line.strip() for line in table.splitlines() if line.endswith(r"\\")]
            self.assertEqual(table.count(r"\midrule"), 1)
            self.assertEqual(len(lines), len(labels))
            self.assertNotIn("Full", table)
            self.assertNotIn("*", table)
            for (mode, label), line in zip(labels.items(), lines):
                if mode == "DsFixed":
                    sample, ref = controls["Fixed"], controls["Ar"]
                else:
                    sample, ref = methods[mode], methods["Ar"]
                self.assertEqual(len(sample), size * 2)
                timings = [r["timings"] for r in sample]
                rate = f"{tps(sample):.2f}"
                speed = rf"{tps(sample) / tps(ref):.3f}$\times$"
                if mode in ("Adf", "Ads"):
                    label = rf"\textbf{{{label}}}"
                if mode == "Ads":
                    rate = rf"\textbf{{{rate}}}"
                tau = "---"
                if mode not in ("Ar", "Ngram"):
                    rounds = sum(t["draft_rounds"] for t in timings)
                    tau = f"{1 + sum(t['draft_n_accepted'] for t in timings) / rounds:.2f}"
                self.assertEqual(line, rf"{label} & {rate} & {speed} & {tau}\\")

    def test_different_runs_require_identical_inputs(self):
        joint = [{"id": "test/1", "rep": 0, "block": 0, "position": 0}]
        for earlier in [(0, 0, 0, "test/2"), (1, 0, 0, "test/1"), (0, 0, 1, "test/1")]:
            with self.subTest(earlier=earlier), self.assertRaisesRegex(ValueError, "different prompts or passes"):
                avr.qwen_table({}, joint, {}, [earlier])
