"""Offline consistency checks for the paper and the source files it links to."""

import json
from pathlib import Path
import re
import shutil
import subprocess
import unittest

from paper import measure

ROOT = Path(__file__).resolve().parents[1]
PAPER = ROOT / "paper"


class PaperTest(unittest.TestCase):
    def test_mermaid_sources_match_documentation(self):
        source = []
        for name in ("projection", "choice"):
            with self.subTest(diagram=name):
                source.append((PAPER / f"{name}.mmd").read_text(encoding="utf-8"))
                self.assertTrue((PAPER / f"{name}.pdf").read_bytes().startswith(b"%PDF-"))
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

        citations = {key.strip() for group in re.findall(r"\\cite\{([^}]+)\}", tex)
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
                self.assertIn(r"1.00 & 4.00 & 2.00 & 1.000$\times$", tex)
                self.assertIn(r"\newcommand{\chosenEpoch}{2}", tex)
                self.assertIn(r"\newcommand{\mixedComplete}{9}", tex)
                self.assertIn(r"\newcommand{\vsNgram}{0,00}", tex)
                self.assertIn(r"\newcommand{\fixedVsFull}{0,00}", tex)
                self.assertIn(r"\newcommand{\fullThreshold}{1,000}", tex)
                self.assertIn(r"\newcommand{\spanishShare}{75}", tex)
                self.assertIn(r"\newcommand{\pythonShare}{50}", tex)
                self.assertEqual(list(measure.task_speedups(summary).values()), [(2, 3), (3, 4), (4, 5), (5, 6)])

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

    @unittest.skipUnless(shutil.which("pdftotext"), "Poppler is needed to inspect the rendered PDF")
    def test_pdf_matches_table_and_chart(self):
        text = subprocess.check_output(["pdftotext", "-layout", str(PAPER / "main.pdf"), "-"],
                                       encoding="utf-8")
        summary = measure.RESULTS / "summary.json"
        data = json.loads(summary.read_bytes())
        self.assertNotIn("pending", text)
        table = " ".join(text.split("Table 2.")[1].split("Ablation Study")[0].split())
        for _, name, stat in measure.table_rows(data):
            first, second = stat["tps_by_pass"]
            row = f"{name} {first:.2f} {second:.2f} {stat['tps']:.2f} {stat['versus_ar']:.3f}"
            self.assertIn(row, table)
        chart = text.split("Task-Dependent Performance")[1].split("Figure 3.")[0]
        labels = re.findall(r"\d+\.\d{3}(?=\s*×)", chart)
        expected = [f"{v:.3f}" for pair in measure.task_speedups(data).values() for v in pair]
        self.assertEqual(labels, expected)
