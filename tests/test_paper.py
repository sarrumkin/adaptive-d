"""Offline consistency checks for the paper and the source files it links to."""

import gzip
import json
from pathlib import Path
import re
import shutil
import subprocess
import unittest

from paper import measure, panels

ROOT = Path(__file__).resolve().parents[1]
PAPER = ROOT / "paper"


class PaperTest(unittest.TestCase):
    def test_mermaid_sources_match_documentation(self):
        source = []
        for name in ("projection", "choice"):
            with self.subTest(diagram=name):
                source.append((PAPER / f"{name}.mmd").read_text(encoding="utf-8"))
                self.assertTrue((PAPER / f"{name}.pdf").read_bytes().startswith(b"%PDF-"))
        self.assertIn("Router MLP", (PAPER / "training.mmd").read_text())
        self.assertTrue((PAPER / "training.pdf").read_bytes().startswith(b"%PDF-"))
        docs = [ROOT / "README.md", ROOT / "docs/architecture.md"]
        for doc in docs:
            with self.subTest(document=doc):
                text = doc.read_text(encoding="utf-8")
                blocks = re.findall(r"^```mermaid\n(.*?)^```$", text, re.DOTALL | re.MULTILINE)
                self.assertEqual(source, blocks)

    def test_local_references_and_bibliography(self):
        tex = "\n".join(path.read_text(encoding="utf-8") for path in PAPER.glob("*.tex"))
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
                    for key, v in zip(measure.TASKS, (2, 3, 4, 5))}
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
                self.assertIn("Fixed", labels[fixed])
                self.assertIn("Fixed 8K", labels["russian"])
                tex = measure.render(summary, model, selection)
                self.assertIn(r"EAGLE-3 & 1 & 100.00\% & 2.00 & 1000.00 & 2.00 & 1.000$\times$", tex)
                self.assertIn(r"\newcommand{\chosenEpoch}{2}", tex)
                self.assertIn(r"\newcommand{\mixedComplete}{9}", tex)
                self.assertIn(r"\newcommand{\vsNgram}{0,00}", tex)
                self.assertIn(r"\newcommand{\fixedVsFull}{0,00}", tex)
                self.assertIn(r"\newcommand{\fullThreshold}{1,000}", tex)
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
                    measure.table_line("round", "Round", dict(rounds=rounds, proposed=proposed, accepted=accepted))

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
                line = measure.benchmark_line(name, result, selected)
                winner = selected["ngram"] if name == "XQuAD" else "round"
                self.assertIn(rf"\textbf{{{stats[winner]['tps']:.2f}}}", line)
                self.assertIn(rf"{delta:+.2f}\%", line)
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
    def test_pdf_matches_table_and_chart(self):
        text = subprocess.check_output(["pdftotext", "-layout", str(PAPER / "main.pdf"), "-"],
                                       encoding="utf-8")
        summary = measure.RESULTS / "summary.json"
        data = json.loads(summary.read_bytes())
        self.assertNotIn("pending", text)
        data["test"], lfm, *_ = panels.panels(data)
        table = " ".join(text.split())
        abstract = table.split("1 Introduction")[0]
        self.assertIn("https://github.com/sarrumkin/adaptive-dspark", abstract)
        sections = ["1 Introduction", "1.4 Team", "2 Related Work", "3 Model Description",
                    "4 Dataset", "5 Experiments", "5.1 Metrics", "5.2 Experiment Setup",
                    "5.3 Baselines", "6 Results", "7 Conclusion", "References"]
        offsets = [table.index(s) for s in sections]
        self.assertEqual(offsets, sorted(offsets))
        conclusion = table[offsets[-2]:offsets[-1]]
        for gain in ("11,12%", "25,91%", "37,15%", "17,77%", "98,94%", "19,30%"):
            self.assertIn(gain, conclusion)
        self.assertNotIn("n-gram", abstract)
        self.assertNotIn("120 запрос", table)
        self.assertIn("штатный DSpark на 25,91%", abstract)
        self.assertIn("DFlash2 — на 11,12%", abstract)
        rows = measure.table_rows(data) + [(m, label, lfm["methods"][m])
                                           for m, label in panels.LFM_NAMES.items()]
        selected = data["selected"]
        limits = {selected[m]: int(selected[m].rsplit("-", 1)[1]) for m in measure.DRAFTERS}
        for mode, name, stat in rows:
            if mode in ("ar", selected["ngram"]):
                draft = "— — — —"
            else:
                length = 1 + stat["accepted"] / stat["rounds"]
                latency = 1000 * stat["decode_s"] / stat["rounds"]
                draft = f"{limits.get(mode, 4)} {stat['acceptance']:.2%} {length:.2f} {latency:.2f}"
            self.assertIn(f"{name} {draft} {stat['tps']:.2f} {stat['versus_ar']:.3f}×", table)
        for name, result in data["test"]["benchmarks"].items():
            modes = (selected["dspark"], selected["dflash2"], selected["ngram"], "round")
            rates = " ".join(f"{result['methods'][m]['tps']:.2f}" for m in modes)
            lengths = " ".join(f"{1 + s['accepted'] / s['rounds']:.2f}" for s in
                               (result["methods"][selected["dflash2"]], result["methods"]["round"]))
            self.assertIn(f"{name} {result['n']} {rates} {result['vs_dflash']['delta_pct']:+.2f}% {lengths}", table)
        chart = re.split(r"Figure \d+[:.]", table.split("Task-Dependent Performance")[1])[0]
        labels = re.findall(r"\d+\.\d{3}(?=\s*×)", chart)
        self.assertIn("on LFM2.5-2.6B", chart)
        self.assertIn("Fixed (Full)", chart)
        self.assertEqual(labels, ["1.005", "1.112", "1.302", "1.334", "1.428", "1.403", "1.484", "1.561"])
        self.assertEqual([v["ar"]["responses"] for v in lfm["families"].values()], [48, 48, 72, 48])
        self.assertIn("11,24%", table)
        self.assertIn("10,66%", table)
        self.assertNotIn("Sensitivity to the translation workload", text)
        self.assertNotIn("Output checks and reproducibility", text)
        self.assertNotIn("На переводах Qwen", text)
        self.assertIn("References", text.split("Conclusion")[-1])
        self.assertIn("Python 3.521 21.149 2.449", table)
