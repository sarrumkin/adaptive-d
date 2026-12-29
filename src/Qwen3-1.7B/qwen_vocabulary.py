"""Expand the Qwen3 router's small, checked-in vocabulary files for the C++ runner."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

MODEL_SIZE = 151936
TOKEN_COUNT = 151669
SPECIAL = tuple(range(151643, 151657))
# The order here is also the order of the four membership features.
HEADS = {"fr32": 32768, "russian": 8192, "python": 8192, "spanish": 8192}
SOURCE = Path(__file__).resolve().parent
DEFAULT = SOURCE.parents[1] / "artifacts" / SOURCE.name / "vocabularies"


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def read_head(source, name):
    path = source / f"{name}.i32"
    ids = np.fromfile(path, dtype="<i4")
    size = HEADS[name]
    if (path.stat().st_size != 4 * size or len(np.unique(ids)) != size
            or ids.min() < 0 or ids.max() >= TOKEN_COUNT
            or not np.array_equal(ids[:len(SPECIAL)], SPECIAL)):
        raise ValueError(f"Invalid Qwen vocabulary: {name}")
    return ids


def lexicon(source):
    """Assemble little-endian arrays in the exact order consumed by the runner."""
    with np.load(source / "lexicon.npz", allow_pickle=False) as arrays:
        rank = arrays["rank"]
        indicators = arrays["indicators"]
        patterns = arrays["patterns"]
    if (rank.shape != (MODEL_SIZE,) or rank.dtype != "<f8"
            or indicators.shape != (MODEL_SIZE, 12) or indicators.dtype != bool
            or patterns.shape != (MODEL_SIZE,) or patterns.dtype != "S6"
            or not np.all(np.isfinite(rank))):
        raise ValueError("Invalid Qwen lexicon")
    rows = np.zeros((MODEL_SIZE, 17), dtype="<f4")
    rows[:, 0] = rank
    rows[:, 5:] = indicators
    for column, name in enumerate(HEADS, start=1):
        ids = read_head(source, name)
        if name == "fr32" and not np.array_equal(ids, np.argsort(rank)[:len(ids)]):
            raise ValueError("FR32 and the router's frequency ranks disagree")
        rows[ids, column] = 1
    return rank.tobytes() + rows.tobytes() + patterns.tobytes()


def pack(out, source=DEFAULT):
    """Verify all inputs before publishing the expanded vocabulary files."""
    expected = json.loads((source / "manifest.json").read_bytes())["sha256"]
    files = [f"{name}.i32" for name in HEADS]
    for filename in [*files, "lexicon.npz"]:
        if digest(source / filename) != expected[filename]:
            raise ValueError(f"Unexpected digest for {filename}")
    binary = lexicon(source)
    if hashlib.sha256(binary).hexdigest() != expected["lexicon.bin"]:
        raise ValueError("Unexpected digest for lexicon.bin")
    out.mkdir(parents=True, exist_ok=True)
    for filename in files:
        (out / filename).write_bytes((source / filename).read_bytes())
    (out / "lexicon.bin").write_bytes(binary)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("build/qwen/vocabularies"))
    pack(parser.parse_args().out)
