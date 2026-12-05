"""Fit and export an 8192-row LFM2.5-2.6B Q8_0 DSpark drafter from training summaries."""
import argparse
import json
from pathlib import Path
import sys

import numpy as np
from tokenizers import Tokenizer

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "model"))
from shortlist import ASSETS, digest, export
from task_vocabulary import rank_tokens


def fit(references, teacher, tokenizer):
    counts = np.zeros(128000, dtype=np.int64)
    generated = np.zeros_like(counts)
    with references.open() as stream:
        for line in stream:
            text = json.loads(line)["summary"]
            np.add.at(counts, tokenizer.encode(text, add_special_tokens=False).ids, 1)
    with teacher.open() as stream:
        for line in stream:
            row = json.loads(line)
            length = row["content_tokens"]
            if type(length) is not int or not 0 <= length <= len(row["tokens"]):
                raise ValueError("Invalid content_tokens in a teacher response")
            tokens = row["tokens"][:length]
            if any(type(t) is not int or not 0 <= t < generated.size for t in tokens):
                raise ValueError("Invalid teacher token ID")
            np.add.at(generated, tokens, 1)
    return rank_tokens(counts, generated), int(counts.sum()), int(generated.sum())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("references", "teacher", "tokenizer", "draft", "target", "output-dir"):
        parser.add_argument("--"+arg, required=True, type=Path)
    args = parser.parse_args()
    if args.output_dir.exists() and any(args.output_dir.iterdir()):
        parser.error("Choose an empty output directory for the new checkpoint")
    for name, path in (("tokenizer", args.tokenizer), ("target", args.target), ("drafter", args.draft)):
        if digest(path) != ASSETS[name]["sha256"]:
            parser.error(f"Unexpected {name} SHA-256")
    ids, human_n, teacher_n = fit(args.references, args.teacher, Tokenizer.from_file(str(args.tokenizer)))
    args.output_dir.mkdir(parents=True, exist_ok=True)
    args.ids = args.output_dir / "rank.json"
    args.ids.write_text(json.dumps(ids, separators=(",", ":")) + "\n")
    args.sizes = [8192]
    manifest = export(args)
    provenance = dict(reference_tokens=human_n, teacher_tokens=teacher_n,
                      reference_sha256=digest(args.references), teacher_sha256=digest(args.teacher))
    (args.output_dir/"fit.json").write_text(json.dumps(provenance, indent=2)+"\n")
    print(json.dumps(manifest["results"]["8192"], indent=2))
