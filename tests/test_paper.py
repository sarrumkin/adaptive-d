"""Offline consistency checks for the paper and the source files it links to."""

import gzip
import json
from pathlib import Path
import re
import shutil
import subprocess
import unittest

from paper import avr, measure, panels

ROOT = Path(__file__).resolve().parents[1]
PAPER = ROOT / "paper"
FIGURES = PAPER / "figures"


class PaperTest(unittest.TestCase):
    @unittest.skipUnless(shutil.which("pdfinfo"), "Poppler is needed to inspect PDF links")
    def test_pdf_author_and_repository_links(self):
        info = subprocess.check_output(["pdfinfo", str(PAPER / "main.pdf")], encoding="utf-8")
        self.assertRegex(info, r"(?m)^Author:\s+Vladislav Enbaev\s*$")
        # A visible URL and the underlying clickable annotation can differ.
        project = "https://github.com/sarrumkin/adaptive-d"
        annotations = subprocess.check_output(
            ["pdfinfo", "-url", str(PAPER / "main.pdf")], encoding="utf-8"
        )
        links = set(re.findall(r"https://github\.com/sarrumkin/\S+", annotations))
        tex = "\n".join(path.read_text(encoding="utf-8") for path in PAPER.glob("*.tex"))
        expected = {project}
        expected.update(f"{project}/blob/main/{path}" for path in re.findall(r"\\repo\{([^}]+)\}", tex))
        expected.update(re.findall(re.escape(project) + r"/tree/[^}]+", tex))
        self.assertEqual(links, expected)

    def test_mermaid_sources_match_documentation(self):
        source = []
        for name in ("projection", "choice"):
            with self.subTest(diagram=name):
                source.append((FIGURES / f"{name}.mmd").read_text(encoding="utf-8"))
                self.assertTrue((FIGURES / f"{name}.pdf").read_bytes().startswith(b"%PDF-"))
        self.assertIn("Router MLP", (FIGURES / "training.mmd").read_text())
        self.assertTrue((FIGURES / "training.pdf").read_bytes().startswith(b"%PDF-"))
        docs = [ROOT / "README.md", ROOT / "docs/architecture.md"]
        for doc in docs:
            with self.subTest(document=doc):
                text = doc.read_text(encoding="utf-8")
                blocks = re.findall(r"^```mermaid\n(.*?)^```$", text, re.DOTALL | re.MULTILINE)
                self.assertEqual(source, blocks)

    def test_local_references_and_bibliography(self):
        tex = "\n".join(path.read_text(encoding="utf-8") for path in PAPER.rglob("*.tex"))
        for href in re.findall(r"\\href\{([^}]+)\}", tex):
            if href.startswith("https://"):
                continue
            with self.subTest(link=href):
                target = (PAPER / href.split("#")[0]).resolve()
                self.assertTrue(target.is_relative_to(ROOT))
                self.assertTrue(target.exists())

        for name in re.findall(r"\\repo\{([^}]+)\}", tex):
            with self.subTest(repository_link=name):
                self.assertTrue((ROOT / name).is_file())

        citations = {key.strip() for group in re.findall(r"\\cite[pt]?(?:\[[^\]]*\]){0,2}\{([^}]+)\}", tex)
                     for key in group.split(",")}
        bibliography = (PAPER / "lit.bib").read_text(encoding="utf-8")
        keys = re.findall(r"^@\w+\{([^,]+),", bibliography, re.MULTILINE)
        self.assertCountEqual(keys, citations)


def example_results(fixed):
    """Build a tiny in-memory schema fixture. The generator never saves it."""
    chosen = dict(fixed=fixed, fixed8="russian", ngram="ngram-2-4",
                  dspark="dspark-4", dflash2="dflash2-3", eagle3="eagle3-1")
    policy = {"heads": list(measure.HEADS), "prices_ms": [3, 2, 1, 1, 1], "lambda": 1.0}
    model = dict(epoch=2, policy=policy, train_examples=10, calibration_examples=2,
                 checkpoints=[dict(epoch=2, proxy_ratio=1.0, rate=1.0)])
    selection = dict(selected=chosen, prices_ms=policy["prices_ms"])
    pair = dict(delta_pct=0.0, ci95_pct=[-1.0, 1.0])

    def panel(n, modes):
        methods = {
            key: dict(tps=2.0, tps_by_pass=[1.0, 4.0], versus_ar=1.0, responses=n,
                      rounds=0 if key == "ar" else 3, proposed=0 if key == "ar" else 3,
                      accepted=0 if key == "ar" else 3,
                      counted_tokens=6, decode_s=3.0, mean_response_s=1.0, mismatched_pairs=0)
            for key in modes
        }
        contrasts = [dict(pair, candidate="round", reference=key) for key in modes if key != "round"]
        contrasts.append(dict(pair, candidate="specialists", reference="russian"))
        families = {key: {"ar": dict(tps=1, versus_ar=1), fixed: dict(tps=v, versus_ar=v),
                          "round": dict(tps=v+1, versus_ar=v+1, accepted_per_round=0.25)}
                    for key, v in zip(("translation", "qa", "math", "code"), (2, 3, 4, 5))}
        return dict(methods=methods, families=families, contrasts=contrasts)

    modes = ["ar", chosen["ngram"], *(chosen[k] for k in measure.DRAFTERS), *measure.HEADS, *measure.ROUTED]
    test = panel(240, modes)
    test["routing"] = {"round": {"switched_responses": 20, "by_workload": {
        "flores-ru-es": {"spanish": 3, "russian": 1}, "humaneval-py": {"python": 2, "full": 2}}}}
    mixed = panel(24, {"ar", fixed, "russian", *measure.ROUTED})
    mixed["quality"] = {"round": {"mixed": dict(n=12, metric="structure", value=9)}}
    summary = dict(selected=chosen, policy=policy, test=test, mixed=mixed, calibration=dict(full_vs_stock=pair))
    return summary, model, selection


class MeasurementTest(unittest.TestCase):
    def test_fixed_aliases_do_not_duplicate_runs(self):
        for fixed in ("full", "fr32", "russian"):
            with self.subTest(fixed=fixed):
                summary, model, selection = example_results(fixed)
                rows = measure.table_rows(summary)
                self.assertCountEqual([row[0] for row in rows], summary["test"]["methods"])
                labels = {mode: label for mode, label, _ in rows}
                self.assertEqual(labels["full"], "Full")
                self.assertEqual(labels["fr32"], "Pruned-Fixed (FR32)")
                self.assertEqual(labels["russian"], "Pruned-Fixed (Russian 8K)")
                self.assertEqual(labels["once"], "Route once")
                tex = measure.render(summary, model, selection)
                self.assertIn(r"\newcommand{\eagleK}{1}", tex)
                self.assertIn(r"\newcommand{\chosenEpoch}{2}", tex)
                self.assertIn(r"\newcommand{\mixedComplete}{9}", tex)
                self.assertIn(r"\newcommand{\vsNgram}{0.00}", tex)
                self.assertIn(r"\newcommand{\fixedVsFull}{0.00}", tex)
                self.assertIn(r"\newcommand{\fullThreshold}{1.000}", tex)
                self.assertIn(r"\newcommand{\pythonShare}{50}", tex)

    def test_incomplete_or_inconsistent_results_fail(self):
        summary, model, selection = example_results("fr32")
        model["epoch"] = 4
        with self.assertRaisesRegex(ValueError, "checkpoint"):
            measure.render(summary, model, selection)
        model["epoch"] = 2
        summary["test"]["families"]["math"]["round"]["versus_ar"] = 1.0
        with self.assertRaisesRegex(ValueError, "AR reference"):
            measure.render(summary, model, selection)
        summary["test"]["methods"]["ar"]["responses"] -= 1
        with self.assertRaisesRegex(ValueError, "responses"):
            measure.render(summary, model, selection)

    def test_tex_matches_audited_inputs(self):
        self.assertEqual(measure.OUTPUT.read_text(encoding="utf-8"), measure.source())

    def test_invalid_draft_counters_fail(self):
        for rounds, proposed, accepted in [(0, 0, 0), (3, 2, 1), (3, 13, 1), (3, 6, 7), (3, 6, -1)]:
            with self.subTest(counts=(rounds, proposed, accepted)):
                with self.assertRaisesRegex(ValueError, "Inconsistent draft counts"):
                    measure.validate_draft_counts("round", dict(rounds=rounds, proposed=proposed, accepted=accepted))

    def test_pooled_mean_acceptance_length(self):
        data = json.loads((measure.RESULTS / "summary.json").read_bytes())
        q, lfm, *_ = panels.panels(data)
        for panel, mode, rounds, proposed, accepted, seconds in [
                (q, "round", 8430, 33594, 8644, 173.688918),
                (lfm, "res-augmented", 10636, 42514, 21754, 424.969994)]:
            with self.subTest(mode=mode):
                stats = panel["methods"][mode]
                self.assertEqual((stats["rounds"], stats["proposed"], stats["accepted"]),
                                 (rounds, proposed, accepted))
                self.assertAlmostEqual(stats["acceptance"], accepted / proposed)
                self.assertAlmostEqual(measure.tau(stats), 1 + accepted / rounds)
                self.assertAlmostEqual(measure.round_ms(stats), 1000 * seconds / rounds)
                # Final-token accounting differs from the one-target-token convention.
                self.assertNotEqual(measure.tau(stats), stats["counted_tokens"] / rounds)

    def test_subset_preserves_both_passes_and_divergent_responses(self):
        with gzip.open(panels.LFM) as f:
            rows = list(map(json.loads, f))
        self.assertEqual(len(rows), 1200)
        lm, de = panels.split_panel(rows, panels.LFM_NAMES)
        for name in panels.LFM_NAMES:
            self.assertEqual(len(lm[name]), 216)
            self.assertEqual(de[name]["responses"], 24)
            self.assertTrue(all("es-de" not in r["id"] for r in lm[name]))
        round_stats = panels.summaries(lm)["res-augmented"]
        self.assertEqual(round_stats["counted_tokens"], 32358)
        self.assertEqual(round_stats["mismatched_ids"], 2)
        self.assertEqual(round_stats["mismatched_stops"], 0)
        self.assertAlmostEqual(round_stats["tps"], 32358/424.969994)
        with self.assertRaisesRegex(ValueError, "Unpaired"):
            panels.split_panel(rows[1:], panels.LFM_NAMES)

    def test_fixed_comparison_and_ranking_change(self):
        data = json.loads((measure.RESULTS / "summary.json").read_bytes())
        q, lfm, de, _, events, scores = panels.panels(data)
        self.assertEqual(q["methods"]["round"]["counted_tokens"], 17086)
        self.assertEqual(q["methods"]["round"]["responses"], 216)
        self.assertEqual(q["methods"]["round"]["mismatched_pairs"], 0)
        self.assertEqual(de["round"]["responses"], 24)
        self.assertAlmostEqual(q["methods"]["round"]["tps"], 17086/173.688918)
        self.assertGreater(lfm["fixed"]["ci95_pct"][0], 0)
        self.assertGreater(measure.contrast(q, "round", "fr32")["ci95_pct"][0], 0)
        ng = data["selected"]["ngram"]
        self.assertLess(data["test"]["methods"]["round"]["tps"], data["test"]["methods"][ng]["tps"])
        comparison = measure.contrast(q, "round", ng)
        self.assertGreater(comparison["delta_pct"], 0)
        self.assertLess(comparison["ci95_pct"][0], 0)
        self.assertGreater(comparison["ci95_pct"][1], 0)
        self.assertEqual(events[65]["head"], "python")
        self.assertEqual(scores.argmax(), 3)
        heads = [event["head"] for event in events]
        self.assertEqual(len(heads), 196)
        self.assertEqual(sum(a != b for a, b in zip(heads, heads[1:])), 82)
        self.assertEqual(heads[:58].count("russian"), 52)
        self.assertEqual(heads[58:88].count("python"), 15)
        self.assertEqual(heads[88:].count("russian"), 57)

    def test_paired_benchmark_totals_and_intervals(self):
        data = json.loads((measure.RESULTS / "summary.json").read_bytes())
        q, *_ = panels.panels(data)
        selected = data["selected"]
        expected = {
            # Unique prompts, gain vs DFlash2, lower and upper confidence limits, winning blocks.
            "HumanEval": (12, 7.80, 2.23, 12.70, 10),
            "MultiPL-E": (12, 5.50, -1.56, 11.45, 9),
            "MGSM": (36, 9.03, 6.46, 11.67, 12),
            "XQuAD": (24, 9.69, 2.84, 14.68, 9),
        }
        self.assertEqual(list(q["benchmarks"]), list(expected))
        for name, result in q["benchmarks"].items():
            with self.subTest(dataset=name):
                n, delta, low, high, wins = expected[name]
                self.assertEqual(result["n"], n)
                stats = result["methods"]
                self.assertEqual({s["responses"] for s in stats.values()}, {n * 2})
                pair = result["vs_dflash"]
                self.assertEqual(pair["reference"], selected["dflash2"])
                self.assertEqual((pair["blocks"], pair["wins"]), (12, wins))
                self.assertEqual(round(pair["delta_pct"], 2), delta)
                self.assertEqual([round(x, 2) for x in pair["ci95_pct"]], [low, high])
                winner = selected["ngram"] if name == "XQuAD" else "round"
                self.assertEqual(max(stats, key=lambda mode: stats[mode]["tps"]), winner)
        # Pool counts and times before dividing, even for differently sized workloads.
        for mode, all_rows in q["methods"].items():
            stats = [r["methods"][mode] for r in q["benchmarks"].values()]
            stats.append(q["families"]["translation"][mode])
            self.assertEqual(sum(r["counted_tokens"] for r in stats), all_rows["counted_tokens"])
            self.assertAlmostEqual(sum(r["decode_s"] for r in stats), all_rows["decode_s"])
        for name in measure.DRAFTERS:
            pair = measure.contrast(q, "round", selected[name])
            self.assertEqual(pair["wins"], 12)
            self.assertGreater(pair["ci95_pct"][0], 0)
        eagle = measure.contrast(q, "round", selected["eagle3"])
        self.assertEqual(round(eagle["delta_pct"], 2), 37.15)
        self.assertEqual([round(x, 2) for x in eagle["ci95_pct"]], [34.96, 39.29])

    @unittest.skipUnless(shutil.which("pdftotext"), "Poppler is needed to inspect the rendered PDF")
    def test_pdf_matches_tables_and_routing_example(self):
        text = subprocess.check_output(["pdftotext", "-layout", str(PAPER / "main.pdf"), "-"],
                                       encoding="utf-8")
        summary = measure.RESULTS / "summary.json"
        data = json.loads(summary.read_bytes())
        self.assertNotIn("pending", text)
        data["test"], lfm, *_ = panels.panels(data)
        # Rejoin words hyphenated at the end of a typeset line.
        table = " ".join(re.sub(r"(?<=[a-z])-\s*\n\s*(?=[a-z])", "", text).split())
        self.assertNotRegex(table, r"[\u0400-\u04ff]")
        abstract = table.split("1 Introduction")[0]
        self.assertIn("Vladislav Enbaev", abstract)
        self.assertIn("https://github.com/sarrumkin/adaptive-d.", abstract)
        self.assertIn("Adaptive Vocabulary Routing for Diffusion-Based Speculative Decoding", abstract)
        sections = ["1 Introduction", "1.4 Team", "2 Related Work", "3 Model Description",
                    "3.3 Router Training", "3.4 Integration with Diffusion Drafters",
                    "3.5 Example of a Routing Decision", "4 Dataset", "4.1 Task Definition",
                    "4.2 Data Collection and Annotation", "4.3 Evaluation Datasets",
                    "5 Experiments", "5.1 Metrics", "5.2 Experiment Setup", "5.3 Baselines",
                    "6 Results", "6.1 Overall Performance", "6.2 Why Does Adaptive Vocabulary Routing Work?",
                    "6.3 Vocabulary Switching Within a Response", "6.4 Comparison on HumanEval",
                    "7 Conclusion", "References"]
        offsets = [table.index(s) for s in sections]
        self.assertEqual(offsets, sorted(offsets))
        conclusion = table[offsets[-2]:offsets[-1]]
        results = table[table.index("6 Results"):offsets[-2]]
        for gain in ("3.84%", "5.64%", "3.37%", "4.44%", "3.25%"):
            self.assertIn(gain, conclusion)
        for gain in ("11.63%", "12.30%", "17.77%", "2.61%", "4.73%"):
            self.assertIn(gain, results)
        for obsolete in ("Research Questions", "Source Datasets", "Router Training Dataset",
                         "Contributions", "120 prompts", "Fixed (Full)", "Full (Fixed)"):
            self.assertNotIn(obsolete, table)
        self.assertNotIn("n-gram", abstract)
        self.assertNotIn("%", abstract)
        self.assertIn("small language model called the drafter", abstract)
        self.assertIn("HumanEval", abstract)
        self.assertEqual(re.findall(r"(\d+\.\d+) tokens/s with (Adaptive-\w+)", abstract),
                         [("171.74", "Adaptive-DSpark"), ("169.79", "Adaptive-DFlash2")])
        self.assertIn("stock DSpark by 25.39%", results)
        self.assertIn("DFlash2 by 10.93%", results)
        self.assertEqual(len(re.findall(r"Table \d+:", table)), 6)
        self.assertEqual(results.count("Tokens/s (TPS)"), 4)
        self.assertEqual(results.count("Method Tokens/s (TPS) Speedup vs. AR Tokens per check"), 4)
        self.assertNotIn("Round, ms", results)
        self.assertIn("no public DFlash2 or EAGLE-3 weights", table)
        self.assertIn("no publicly available DFlash2 or EAGLE-3 weights compatible with LFM", results)
        self.assertIn("7.63%", results)
        # Each caption has its own full-width table with the matched AR reference.
        test, _ = avr.load("test")
        main = {k: [r for r in rows if not panels.german(r)] for k, rows in test.items()}
        def human_stats(name):
            return panels.summaries(avr.load(name)[0], ar="Ar")

        lfm_stats = {avr.LFM_MODES[k]: s for k, s in lfm["methods"].items()}
        for number, name, labels, stats in [
                (3, "Qwen3-1.7B, 108 prompts.", avr.QWEN_ROWS, panels.summaries(main, ar="Ar")),
                (4, "LFM2.5-2.6B, 108 prompts.", avr.LFM_ROWS, lfm_stats),
                (5, "Qwen3-1.7B, HumanEval (164).", avr.QWEN_ROWS, human_stats("humaneval")),
                (6, "LFM2.5-2.6B, HumanEval (164).", avr.LFM_ROWS, human_stats("lfm"))]:
            title = f"Table {number}: {name}"
            self.assertIn(title, results)
            body = results.split(title)[1].split(f"Table {number + 1}:")[0].split("6.2 Why Does")[0]
            self.assertNotIn("Full", body)
            if number in (3, 5):
                paired = data["test"]["methods"] if number == 3 else human_stats("qwen")
                stats["DsFixed"] = paired["fr32" if number == 3 else "Fixed"]
            self.assertNotRegex(body, r"[*∗⋆]")
            self.assertNotIn("Separate run on the same inputs", body)
            for mode, label in labels.items():
                if number == 4 and mode == "Ngram":
                    continue
                stat = stats[mode]
                length = "—" if mode in ("Ar", "Ngram") else f"{measure.tau(stat):.2f}"
                row = f"{label} {stat['tps']:.2f} {stat['versus_ar']:.3f}× {length}"
                self.assertIn(row, body)
        self.assertIn("All 196 routing decisions in one Qwen response.", table)
        self.assertNotIn("Task-Dependent Performance", table)
        self.assertNotIn("When no suitable vocabulary is available", table)
        self.assertNotIn("??", table)
        self.assertEqual([v["ar"]["responses"] for v in lfm["families"].values()], [48, 48, 72, 48])
        self.assertNotIn("Sensitivity to the translation workload", text)
        self.assertNotIn("Output checks and reproducibility", text)
        self.assertNotIn("On Qwen translation tasks", table)
        self.assertIn("References", text.split("Conclusion")[-1])
        self.assertIn("Python 3.521 21.149 2.449", table)
