"""Reproduce the Qwen3 panel and install the four draft vocabularies. No inference."""

import argparse
import json
from pathlib import Path
import shutil
import sys
from tempfile import TemporaryDirectory

import numpy as np
from tokenizers import Tokenizer

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from evaluation.data.panel import HERE, MANIFEST, build_inputs
from evaluation.data.vocabulary import rebuild
from scripts.assets import ASSETS, obtain_file, verify
from src.vocabulary.qwen import DEFAULT, HEADS, pack

VOCAB_ONLY = {"Python-3.13.0.tar.xz", "es_gsd-ud-train.conllu",
              "gazeta_train.jsonl", "ultrachat.parquet"}


def get_sources(cache, *, download, rebuild_vocab):
    specs = json.loads((HERE / "sources.json").read_bytes())
    specs["tokenizer.json"] = ASSETS["qwen"]["files"]["tokenizer/tokenizer.json"]
    for name, spec in specs.items():
        if rebuild_vocab or name not in VOCAB_ONLY:
            obtain_file(spec, cache / name, download=download)
    return Tokenizer.from_file(str(cache / "tokenizer.json"))


def compare_vocabularies(recomputed):
    """Match every ID, every flag and the rank of every row before installing."""
    reference = json.loads((DEFAULT / "manifest.json").read_bytes())
    actual = json.loads((recomputed / "manifest.json").read_bytes())
    if actual["counts"] != reference["counts"]:
        raise ValueError("Vocabulary corpus counts changed")
    for name in HEADS:
        file = f"{name}.i32"
        verify(recomputed / file, reference["sha256"][file])
    # ZIP compression may vary. Logarithms can differ at machine precision across CPUs.
    with np.load(DEFAULT / "lexicon.npz") as expected, np.load(recomputed / "lexicon.npz") as got:
        for key in ("patterns", "indicators"):
            np.testing.assert_array_equal(got[key], expected[key])
        np.testing.assert_allclose(got["rank"], expected["rank"], rtol=1e-15, atol=0)


def prepare(out, cache, *, download=False, rebuild_vocab=False):
    """Stage input files until all checks pass. Never replace the bundled model assets."""
    tokenizer = get_sources(cache, download=download, rebuild_vocab=rebuild_vocab)
    out.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=out) as stage:
        inputs = Path(stage) / "inputs"
        banned, urls = build_inputs(cache, tokenizer, inputs)
        for name, sha256 in MANIFEST["inputs"].items():
            verify(inputs / name, sha256)
        if rebuild_vocab:
            recomputed = Path(stage) / "vocabularies"
            rebuild(cache, tokenizer, banned, urls, recomputed)
            compare_vocabularies(recomputed)
        # A CPU-only analysis uses the same tokenizer as inference but no GGUFs.
        dest = out / "models/tokenizer/tokenizer.json"
        if dest.exists():
            verify(dest, ASSETS["qwen"]["files"]["tokenizer/tokenizer.json"]["sha256"])
        else:
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(cache / "tokenizer.json", Path(stage) / "tokenizer.json")
            (Path(stage) / "tokenizer.json").replace(dest)
        # Keep identical binary ranks on machines with different implementations of log().
        pack(out / "vocabularies")
        target = out / "inputs"
        target.mkdir(exist_ok=True)
        for name in MANIFEST["inputs"]:
            (inputs / name).replace(target / name)
    print(f"Verified {out / 'inputs'} and {out / 'vocabularies'}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("build/qwen"),
                        help="Directory for inputs/ and vocabularies/ (default build/qwen)")
    parser.add_argument("--cache", type=Path, default=Path("tmp/inputs-cache"),
                        help="Flat directory of pinned source files (default tmp/inputs-cache)")
    parser.add_argument("--download", action="store_true", help="Fetch missing sources with curl")
    parser.add_argument("--rebuild-vocab", action="store_true",
                        help="Recompute all four vocabulary lists and features from the original corpora")
    args = parser.parse_args()
    prepare(args.out, args.cache, download=args.download, rebuild_vocab=args.rebuild_vocab)


if __name__ == "__main__":
    main()
