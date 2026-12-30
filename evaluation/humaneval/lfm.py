"""Replication on LFM, with a separate calibration history and native tokenization."""
import argparse
import fcntl
from pathlib import Path
import tempfile

from src import LFM_ARTIFACTS
from ..design import ROOT, read, save, sha
from ..engine import ready
from ..study import report
from .lfm_engine import lfm_assets, lfm_panel, measure_lfm
from .panel import HEADER, HERE, digest, load_source
from .replication import LFM_METHODS, lfm_index
from .run import benchmark

def prompt_rows(source, panel):
    raw = load_source(source)
    result = []
    for r in panel:
        text = HEADER + "\n\n" + raw[r["id"].replace("humaneval-py/", "HumanEval/")]
        assert digest(text.encode()) == r["prompt_sha256"]
        result.append(dict(id=r["id"], block=r["block"], position=r["position"], family="code", prompt=text))
    return result


def setup(work, source, out):
    assets = lfm_assets(work)
    assets["router"] = read(LFM_ARTIFACTS / "router/model.json")
    assets["history_sha256"] = sha(HERE / "lfm-history.json")
    panel = lfm_index()
    prompts = prompt_rows(source, panel)
    ready()
    tokenization = lfm_panel(work, out, prompts)
    for r, p in zip(panel, prompts, strict=True):
        r.update(tokenization[r["id"]])
        p.update(tokenization[p["id"]])
    save(out / "lfm-panel.json", panel)
    assets["panel_sha256"] = sha(out / "lfm-panel.json")

    def cell(job, group):
        return measure_lfm(work, out, job, group)

    return prompts, panel, assets, cell


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work", type=Path, required=True)
    parser.add_argument("--source", type=Path, default=ROOT / "build/humaneval/HumanEval.jsonl.gz")
    args = parser.parse_args()
    if not __debug__:
        raise RuntimeError("Enable assertions for timing checks")
    with (Path(tempfile.gettempdir()) / "adaptive-dspark-humaneval.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        report(phase="setup", step=0, of=1, unit="checks")
        out = ROOT / "build/measurement"
        out.mkdir(parents=True, exist_ok=False)
        benchmark(out, "LFM2.5-2.6B Q8_0", LFM_METHODS, "full",
                  *setup(args.work.resolve(), args.source, out), protocol="humaneval-lfm.md")


if __name__ == "__main__":
    main()
