"""Check the reader's path from the README to the paper, experiments and raw records."""
from pathlib import Path
import re
import unittest
from urllib.parse import unquote, urlsplit

from evaluation.design import ROOT, read
from evaluation.humaneval.results import render


def markdown_files():
    # A release archive has no .git directory. Skip local build and data caches.
    yield from ROOT.glob("*.md")
    for folder in ("artifacts", "docs", "evaluation", "paper", "results", "scripts",
                   "src", "tests", "training", "versions"):
        yield from (ROOT / folder).rglob("*.md")


def headings(text):
    """Match the plain Markdown headings used for in-repository section links."""
    for title in re.findall(r"^#{1,6} (.+)$", text, re.MULTILINE):
        yield re.sub(r"[^\w -]", "", title.lower()).replace(" ", "-")


class DocumentationTest(unittest.TestCase):
    def test_local_links_and_heading_anchors(self):
        for source in markdown_files():
            text = source.read_text(encoding="utf-8")
            for url in re.findall(r"\]\(([^)\s]+)\)", text):
                link = urlsplit(url)
                if link.scheme or link.netloc:
                    continue
                with self.subTest(page=str(source.relative_to(ROOT)), url=url):
                    target = (source.parent / unquote(link.path)).resolve() if link.path else source
                    self.assertTrue(target.is_relative_to(ROOT), target)
                    self.assertTrue(target.exists(), target)
                    if link.fragment:
                        self.assertIn(unquote(link.fragment), set(headings(target.read_text(encoding="utf-8"))))

    def test_results_index_matches_paper_tables(self):
        # The Qwen paper rows come from the joint runs. The earlier DSpark
        # study uses the same prompts but has different timings.
        tex = (ROOT / "paper/numbers.tex").read_text()
        numbers = dict(re.findall(r"\\newcommand\{\\(\w+)\}\{([\d.]+)\}", tex))
        index = (ROOT / "results/README.md").read_text().replace("**", "")
        for table, target, workload, dspark, dflash in (
            (3, "Qwen3-1.7B", "108 prompts", "avDAdsTPS", "avDAdfTPS"),
            (4, "LFM2.5-2.6B", "108 prompts", "lfmTPS", None),
            (5, "Qwen3-1.7B", "164 HumanEval tasks", "avHAllAdsTPS", "avHAllAdfTPS"),
            (6, "LFM2.5-2.6B", "164 HumanEval tasks", "avLAllAdsTPS", None),
        ):
            with self.subTest(table=table):
                rates = f"{numbers[dspark]} | {numbers[dflash] if dflash else '—'}"
                self.assertIn(f"| {table} | {target} | {workload} | {rates} |", index)

    def test_humaneval_tables_match_their_exports(self):
        for target in ("qwen", "lfm"):
            with self.subTest(target=target):
                folder = ROOT / "results/humaneval" / target
                groups = read(folder / "summary.json") | read(folder / "additional.json")
                expected = render(read(folder / "provenance.json"), groups)
                self.assertEqual((folder / "README.md").read_text(), expected)
