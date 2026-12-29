"""Audit the archived LFM task IDs against source prompt bodies without saving inputs."""
import argparse
import json
from pathlib import Path
import re

from ..design import ROOT, read, sha
from .panel import HERE, load_source


def audit_history(store, source):
    task_text = {int(key.split("/")[1]): " ".join(text.split())
                 for key, text in load_source(source).items()}
    history = read(HERE / "lfm-history.json")
    archive = history["router_cal"]["run"]
    repo = store / archive / "repo"
    cached = Path((repo / "workspace.txt").read_text().strip()) / "tmp/vocab-k4" / archive
    report = {}
    for key, data in history.items():
        name = data.get("file", "train.json")
        original = key in ("train", "router_cal", "router_test")
        folder = cached if original else store / data["run"] / "repo"
        path = folder / name
        fingerprint = sha(path)
        if "sha256" in data and fingerprint != data["sha256"]:
            raise ValueError(f"{key} archive differs from the frozen source")
        items = [item for block in read(path) for item in block["items"]]
        python_ids, js_ids, by_text = set(), set(), set()
        for item in items:
            text = " ".join(item["prompt"].split())
            by_text.update(i for i, body in task_text.items() if body in text)
            match = re.match(r"^(HumanEval-py|MultiPL-E-js)/(\d+)(?:/|$)", item["id"])
            if match:
                target = python_ids if match[1] == "HumanEval-py" else js_ids
                target.add(int(match[2]))
        if sorted(python_ids | js_ids) != data["ids"] or by_text != python_ids:
            raise ValueError(f"Unresolved HumanEval overlaps in {key}")
        report[key] = dict(archive_run=archive if original else data["run"], file=name,
                           sha256=fingerprint, archive_rows=len(items), python_by_id=sorted(python_ids),
                           python_by_text=sorted(by_text), javascript_by_id=sorted(js_ids))
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--store", type=Path, default=Path.home() / ".local/share/openresearch/local-runs")
    parser.add_argument("--source", type=Path, default=ROOT / "build/humaneval/HumanEval.jsonl.gz")
    args = parser.parse_args()
    print(json.dumps(audit_history(args.store, args.source), indent=2))
