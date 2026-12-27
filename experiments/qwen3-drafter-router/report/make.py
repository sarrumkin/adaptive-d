"""Regenerate the illustrated report from checked data. See reproduction.md for fonts."""
import argparse
import hashlib
import json
from pathlib import Path

from chapters import background, dataset, architecture
from cases import worked
from layout import Paper
from results import accuracy, calibration, cover, evidence, mechanism, paired
from confirmation import independent, composition, divergence

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
ANALYSIS = ROOT / "analysis"


def load(path):
    return json.loads(path.read_bytes())


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def make(path):
    result = load(ANALYSIS / "summary.json")
    diagnostic = load(ANALYSIS / "diagnostics.json")
    quality = load(ANALYSIS / "quality.json")["first_pass"]
    interpretation = load(ROOT / "report/interpretation.json")
    fit = load(DATA / "validation/fits.json")
    hashes = {"panel": digest(DATA / "panel.tsv"), "list": digest(DATA / "shortlist.i32"),
              "router": digest(DATA / "validation/router.bin")}
    assert hashes["router"] == fit["weights_sha256"]
    assert interpretation["result_sha256"] == digest(ANALYSIS / "summary.json")
    assert interpretation["replication_sha256"] == digest(ANALYSIS / "replication/summary.json")
    assert interpretation["target_sha256"] == digest(ANALYSIS / "target.json")
    replica = load(ANALYSIS / "replication/summary.json")
    path.parent.mkdir(parents=True, exist_ok=True)
    paper = Paper(path)
    cover(paper, result, interpretation["followup"])
    background(paper)
    dataset(paper)
    architecture(paper, load(DATA / "train/reference.json"), fit, diagnostic)
    calibration(paper, load(DATA / "cal/selection.json"), diagnostic)
    worked(paper)
    paired(paper, result)
    mechanism(paper, result)
    accuracy(paper, result, quality, interpretation["examples"])
    independent(paper, replica, interpretation["replication"])
    composition(paper, replica, load(ANALYSIS / "replication/quality.json")["first_pass"])
    divergence(paper, load(ANALYSIS / "target.json"), load(ANALYSIS / "probe-extended.json"))
    evidence(paper, result, load(DATA / "validation/validation.json"), hashes, interpretation["limits"])
    assert paper.page == 13
    paper.save()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=ROOT / "report.pdf")
    args = parser.parse_args()
    make(args.out)
