"""Offline consistency checks for the paper and the source files it links to."""

from pathlib import Path
import re
import unittest

ROOT = Path(__file__).resolve().parents[1]
PAPER = ROOT / "paper"


class PaperTest(unittest.TestCase):
    def test_mermaid_sources_match_documentation(self):
        source = []
        for name in ("projection", "choice"):
            with self.subTest(diagram=name):
                source.append((PAPER / f"{name}.mmd").read_text(encoding="utf-8"))
                self.assertTrue((PAPER / f"{name}.pdf").read_bytes().startswith(b"%PDF-"))
        for doc in ("README.md", "docs/architecture.md"):
            with self.subTest(document=doc):
                text = (ROOT / doc).read_text(encoding="utf-8")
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
